import { $, $$, escapeHtml, toast, closeOverlay } from "./dom.js";
import { keys } from "./text.js";
import { state, snapshot } from "./state.js";
import {
  ICONS, BLOCK_SPECS, MODEL_CATALOG, REQUIRED, CHOICES, BOOLEAN_KEYS,
  OPERATOR_REMOVED, TRANSOLVER_REJECTED, AB_UPT_REJECTED, VARIATIONAL_REMOVED,
  SIMULGEN_REMOVED_NOOPS, PARALLEL_MODE_CHOICES, MODEL_CHOICES,
  MGN_NATIVE_REMOVED, MGN_VARIATIONAL_IGNORED,
  CONFIG_SECTIONS, HELP, PRESET_SOURCES, SDFFLOW_STRUCTURAL_KEYS
} from "./constants.js";
import { apiRequest, requireRuntime } from "./api.js";
import { addBlock, selectNode } from "./graph.js";
import {
  applyGraphAutofill, autoFillCount, autoFillMeta,
  markManualConfigValue, resetManualConfigValues
} from "./autofill.js";

/**
 * Adopt a pasted / loaded config without silently severing the graph.
 *
 * This used to mark EVERY key manual, so importing a .txt or pressing
 * "Parse & apply" detached dataset_dir, modelpath, infer_dataset and the rest
 * from the blocks feeding them -- even when the pasted value was character for
 * character what the graph was already supplying. Rewiring the canvas afterwards
 * then changed nothing, with no sign why.
 *
 * A key becomes a manual override only when its new value actually differs from
 * what the graph supplies. Returns the keys that genuinely were overridden, so
 * the caller can say so instead of leaving it to be discovered.
 */
export function retainExplicitConfig(node) {
  const same = (left, right) => String(left ?? "").trim() === String(right ?? "").trim();
  // node.autoFill still holds the bindings in force before the paste; each
  // entry's `value` is what the graph wants that key to be.
  const graphValues = new Map(
    Object.entries(node.autoFill || {}).map(([key, meta]) => [key, meta?.value])
  );
  resetManualConfigValues(node);
  Object.entries(node.config).forEach(([key, value]) => {
    if (graphValues.has(key) && same(graphValues.get(key), value)) return;
    markManualConfigValue(node, key, value);
  });
  applyGraphAutofill();
  const manual = new Set(node.manualConfigKeys || []);
  return [...graphValues.keys()].filter(key => manual.has(key));
}

export function overrideMessage(overridden) {
  if (!overridden.length) return [];
  return [{
    type: "warn",
    text: `${overridden.join(", ")} now override the graph and no longer follow the connected blocks. Clear a field to hand it back to the graph.`
  }];
}

export function requiredFor(modelId, mode) {
  const canonicalModel = String(modelId || "").toLowerCase();
  const canonicalMode = String(mode || "").toLowerCase();
  // Prefer the live spec (fetched in connectRuntime): the hardcoded map drifts, and
  // over-claiming is worse than under-claiming — it demanded param_dir for every
  // SimulGen mode even though the spec only needs it for lc_data_type csv/image,
  // pushing users away from the hdf5/cond_var conditioner path. Conditional rules
  // stay with the authoritative preflight rather than being mirrored here.
  const liveRequired = MODEL_CATALOG[canonicalModel]?.required?.[canonicalMode];
  if (liveRequired) return new Set(liveRequired);
  const modelRequired = REQUIRED[canonicalModel]?.[canonicalMode];
  if (modelRequired) return new Set(modelRequired);
  return new Set(canonicalMode === "inference"
    ? keys(`model mode gpu_ids modelpath infer_dataset input_var output_var`)
    : keys(`model mode gpu_ids dataset_dir modelpath input_var output_var training_epochs batch_size learningr`));
}

/** Defaults published by the live MethodSpec, kept separate from the Studio's
 * opinionated new-block values so the raw config remains explicit. */
export function backendDefaultsFor(modelId, mode) {
  const model = MODEL_CATALOG[String(modelId || "").toLowerCase()] || {};
  const canonicalMode = String(mode || "").toLowerCase();
  return {
    ...(model.backendDefaults || {}),
    ...(model.backendDefaultsByMode?.[canonicalMode] || {})
  };
}

// COARSE_ONLY_KEYS in ai_cae4all/specs/meshgraphnets_variational.py.
const MGNV_COARSE_ONLY = keys(`latent_ch vae_local_mp_layers local_inject prior_arch prior_param prior_tf_heads prior_tf_dropout prior_fm_draws prior_cond_noise prior_trunk`);

/** The keys the MGN-V spec warns are ignored for the chosen latent variant
 * (MGNV-LATENT-INACTIVE, MGNV-LATENT-KL-WEIGHT, MGNV-LATENT-MMD-WEIGHT in
 * ai_cae4all/specs/meshgraphnets_variational.py); unset means the spec default
 * (latent_type global, latent_reg mmd). */
function mgnvLatentInactive(key, config) {
  const pick = (name, fallback) => String(config?.[name] ?? "").trim().toLowerCase() || fallback;
  if (MGNV_COARSE_ONLY.includes(key)) return pick("latent_type", "global") === "global";
  if (key === "lambda_mmd_g") return pick("latent_type", "global") !== "hybrid" || pick("latent_reg", "mmd") !== "mmd";
  if (["local_dropout", "local_warmup_epochs", "zg_anchor_weight"].includes(key)) return pick("latent_type", "global") !== "hybrid";
  if (key === "posterior_max_std_g") return pick("latent_type", "global") === "local";
  if (key === "prior_tf_heads" || key === "prior_tf_dropout") return pick("prior_arch", "gnn") !== "transformer";
  if (key === "kl_weight") return pick("latent_reg", "mmd") !== "kl";
  if (key === "lambda_mmd") return pick("latent_reg", "mmd") === "kl";
  return false;
}

export function keyDisposition(modelId, key, config = null) {
  // The multiscale trainer prints "[message_passing_num is IGNORED when
  // use_multiscale=True]" and then obeys mp_per_level instead, but the sheet
  // showed the key as a live, "set" value -- so anyone tuning HI-MGN would
  // reasonably turn that number and see nothing change. Both shipped HI-MGN
  // paths leave message_passing_num in the config, which makes it worse.
  if (key === "message_passing_num" && config && isTruthyConfigValue(config.use_multiscale)) return "inactive";
  if (modelId === "meshgraphnets") {
    if (MGN_NATIVE_REMOVED.has(key)) return "removed";
    if (MGN_VARIATIONAL_IGNORED.has(key)) return "inactive";
  }
  if (modelId === "transolver" && TRANSOLVER_REJECTED.has(key)) return "removed";
  if (modelId === "ab_upt" && AB_UPT_REJECTED.has(key)) return "removed";
  if (modelId === "meshgraphnets-v" && VARIATIONAL_REMOVED.has(key)) return "removed";
  if (modelId === "meshgraphnets-v" && mgnvLatentInactive(key, config)) return "inactive";
  if (modelId === "simulgenvae" && SIMULGEN_REMOVED_NOOPS.has(key)) return "removed";
  if (["point_deeponet", "deeponet", "fno"].includes(modelId)) {
    if (OPERATOR_REMOVED.has(key)) return "removed";
    const owner = key.startsWith("point") ? "point_deeponet" : key.startsWith("deeponet_") ? "deeponet" : key.startsWith("fno_") ? "fno" : "";
    if (owner && owner !== modelId) return "inactive";
  }
  // SDFFlow's opt_* keys are the CAD Generator's (constants.js
  // SDFFLOW_OPTIMIZE_KEYS): training never reads them, and evaluate reads only
  // the structural ones, through its condition audit. A block a graph saved in
  // a generation mode, from before those modes moved, still reads them all.
  if (modelId === "sdfflow" && key.startsWith("opt_")) {
    const mode = String(config?.mode || "").trim().toLowerCase();
    if (mode === "sample" || mode === "optimize") return "active";
    return mode === "evaluate" && SDFFLOW_STRUCTURAL_KEYS.includes(key) ? "active" : "generator";
  }
  if (key.startsWith("_") || ["num_timesteps", "num_node_types", "log_dir"].includes(key)) return "runtime";
  return "active";
}

// Modes a route runs from its execution block rather than its model block:
// SDFFlow's generation modes are the CAD Generator's, which carries their rows
// (num_samples, the optimization settings, ...). The model block trains and
// evaluates; a block saved in one of these modes keeps it on its list.
const EXECUTION_BLOCK_MODES = { sdfflow: ["sample", "reconstruct", "interpolate", "optimize"] };

/** The modes a model block offers, keeping the one it is saved in. */
export function blockModes(modelId, current = "") {
  const saved = String(current ?? "").trim().toLowerCase();
  const moved = EXECUTION_BLOCK_MODES[modelId] || [];
  return MODEL_CATALOG[modelId].modes.filter(mode => !moved.includes(mode) || mode === saved);
}

function isTruthyConfigValue(value) {
  return ["true", "1", "yes"].includes(String(value ?? "").trim().toLowerCase());
}

/**
 * Warn about keys a *switch you just flipped* made mandatory.
 *
 * `requiredFor` deliberately mirrors only the spec's per-mode required set and
 * leaves conditional rules to the authoritative preflight -- a good call, since
 * mirroring the full rule set here would drift. The cost showed up in practice:
 * turning on use_multiscale makes voronoi_clusters and mp_per_level mandatory
 * (MGN-MULTI-REQ), yet nothing in the sheet said so, and the shipped HI-MGN
 * preset shipped without them, so the first sign of trouble was four errors
 * from a preflight six seconds later -- or a failed run.
 *
 * This stays a hint, not a badge: preflight remains the authority, and the text
 * names the rule so it is obvious where the requirement comes from.
 */
function conditionallyMissing(modelId, config) {
  const notes = [];
  const isMesh = ["meshgraphnets", "meshgraphnets-v"].includes(modelId);
  if (isMesh && isTruthyConfigValue(config.use_multiscale)) {
    const needed = ["coarsening_type", "multiscale_levels", "voronoi_clusters", "mp_per_level"]
      .filter(key => String(config[key] ?? "").trim() === "");
    if (needed.length) {
      notes.push({
        type: "warn",
        text: `use_multiscale is True, so MGN-MULTI-REQ also requires: ${needed.join(", ")}`
      });
    }
    const levels = Number(config.multiscale_levels);
    const entries = String(config.mp_per_level ?? "").split(",").map(item => item.trim()).filter(Boolean);
    if (Number.isFinite(levels) && levels > 0 && entries.length && entries.length !== 2 * levels + 1) {
      notes.push({
        type: "warn",
        text: `mp_per_level needs ${2 * levels + 1} entries for multiscale_levels ${levels}; it has ${entries.length}.`
      });
    }
  }
  return notes;
}

export function sectionFor(modelId, key, required, config = null) {
  if (keyDisposition(modelId, key, config) !== "active") return "Inactive / rejected";
  if (required.has(key)) return "Required";
  if (key.startsWith("opt_")) return "Optimization";
  if (/dataset|modelpath|output_dir|log_file|pipeline_log|param_dir|input_mesh|sidecar|split_seed|split_group_attr/.test(key)) return "Data & output";
  if (/^(point_|pointnet_|deeponet_|fno_|encoder_|decoder_|fm_arch|fm_blocks|fm_hidden|fm_cond_hidden|latent_|latent_dim|vae_local_mp_layers|message_passing|slice_num|num_layers|num_heads|attention_kernel|mlp_ratio|coarsening|multiscale|mp_per_level|positional|fourier|operator_dim|global_condition|num_filter|lc_filter|network_size)/.test(key)) return "Architecture";
  // SAR's stage-prefixed network shapes (vae_* graph VAE, sar_* Transolvers).
  if (/^(vae_num_layers|vae_d_model|vae_latent_features|sar_num_iters|sar_num_cond_layers|sar_num_ar_layers|sar_num_sampler_layers|sar_d_model|sar_num_slices|sar_num_heads)$/.test(key)) return "Architecture";
  // LDGN's graph VAE (vae_depths, vae_fnns_*) and latent denoiser (ldgn_*).
  if (/^(vae_depths|vae_fnns_depth|vae_fnns_width|vae_aggr|vae_norm_latents|ldgn_depths|ldgn_fnns_depth|ldgn_fnns_width|ldgn_aggr|ldgn_diffusion_steps|ldgn_schedule|ldgn_learnable_variance)$/.test(key)) return "Architecture";
  // Network-shape keys the prefix-anchored test above misses. Without these,
  // MLP showed an "Architecture / 0" tab while hidden_layers, activation,
  // output_activation, and norm sat in "Advanced", and every mesh route filed
  // its auxiliary encoder/prior sizes there too. Each name is matched exactly
  // so the later Training / Resources / Inference tests keep the keys they own.
  if (/^(hidden_layers|activation|output_activation|norm|pool_type|unpool_type|pool_heads|bipartite_unpool|residual_scale|use_spatial_attention|fm_heads|vae_latent_dim|vae_encoder_mp_layers|prior_hidden_dim|prior_mp_layers)$/.test(key)) return "Architecture";
  if (/training_epochs|learningr|_lr_|weight_decay|warmup|batch_size|loss|dropout|grad_|noise|ema|kl_|beta|eikonal|surface_weight|normal_weight|alpha|lambda_|free_bits|mmd|recon_loss|recon_iter|draws_per_epoch/.test(key)) return "Training";
  if (/gpu|parallel|worker|prefetch|amp|compile|checkpointing|cache|profile|fsdp|pipeline_microbatches|chunk_size|load_all|dense_attention/.test(key)) return "Resources & runtime";
  if (/^infer|^test|^val_|^sample_|^spread_|save_rollouts|display|plot|histogram|num_samples|candidate_multiplier|cfg_scale|condition_|cond_|ode_steps|best_by|mc_resolution|sample_index|source_num_samples|posterior_noise|timesteps_reduced/.test(key)) return "Inference & evaluation";
  return "Advanced";
}

export function choicesFor(modelId, key, config = null) {
  if (key === "model") return [modelId];
  if (key === "mode") return blockModes(modelId, config?.mode);
  if (BOOLEAN_KEYS.has(key) || /^use_/.test(key)) return ["False", "True"];
  if (key === "parallel_mode") {
    // Mirrors each spec's own validator exactly: sdfflow/simulgenvae take
    // single|ddp|fsdp ("single" being the right pick on a one-GPU box);
    // Transolver takes ddp|node_shard (TRANS-PARALLEL-001 rejects model_split);
    // model_split is fno-only among the operators (NOVAR-PARALLEL-002),
    // so deeponet/point_deeponet are ddp-only.
    return PARALLEL_MODE_CHOICES[modelId] || ["ddp"];
  }
  return MODEL_CHOICES[modelId]?.[key] || CHOICES[key] || null;
}

function canonicalConfigValue(key, value) {
  const text = String(value ?? "").trim();
  if (key === "model" || key === "mode") return text.toLowerCase();
  if ((BOOLEAN_KEYS.has(key) || /^use_/.test(key)) && /^(true|false)$/i.test(text)) {
    return text.toLowerCase() === "true" ? "True" : "False";
  }
  const choices = CHOICES[key];
  return choices?.find(choice => String(choice).toLowerCase() === text.toLowerCase()) ?? text;
}

/** Match the authoritative suite parser: config keys are case-insensitive. */
export function normalizeConfigValues(values = {}) {
  const normalized = {};
  Object.entries(values).forEach(([rawKey, value]) => {
    const key = String(rawKey).trim().toLowerCase();
    if (key) normalized[key] = canonicalConfigValue(key, value);
  });
  return normalized;
}

// The flat format has no representation for an empty value: "key" with nothing
// after it fails the native parser as CFG-SYNTAX-001, which then masks the
// actionable CFG-REQ-001 for that same key. Omitting it reports "required" instead.
const hasValue = value => String(value ?? "").trim() !== "";

/** Keep the legacy aligned columns while guaranteeing the native parser's
 * required whitespace separator for keys longer than the alignment width. */
export function flatConfigLine(key, value) {
  const name = String(key);
  return `${name}${" ".repeat(Math.max(1, 29 - name.length))}${value}`;
}

/**
 * Keys the Studio writes onto a block for its own bookkeeping.
 *
 * They are not config: `run.js` stamps the last run's results onto the block so
 * the canvas can show the evidence, and `rawConfig` then emitted them as
 * "unknown keys" into the flat .txt handed to the launcher -- which answered
 * with CFG-UNKNOWN-001 for each, and would reject the config outright under
 * --strict. Every config the Studio exported after a successful run carried
 * them. Genuinely unknown keys (a user's typo) must still be emitted, so this
 * is a fixed list rather than a catch-all filter.
 */
const STUDIO_ONLY_KEYS = new Set([
  "results_path", "results_samples", "results_dir", "report_path", "evaluated_samples",
  "export_path", "job_id", "model_id", "dataset_path", "checkpoint_path",
  "parameters_path", "prediction_path", "truth_path", "compatibility", "binding"
]);

export function rawConfig(values, catalog) {
  const normalized = normalizeConfigValues(values);
  const ordered = catalog.filter(key => Object.hasOwn(normalized, key) && hasValue(normalized[key]));
  const unknown = Object.keys(normalized)
    .filter(key => !catalog.includes(key) && hasValue(normalized[key]) && !STUDIO_ONLY_KEYS.has(key))
    .sort();
  return [...ordered, ...unknown].map(key => flatConfigLine(key, normalized[key])).join("\n");
}

export function parseConfig(text) {
  const values = {};
  const messages = [];
  const seen = new Set();
  // Counted so the lossy direction is reported rather than discovered: the form
  // holds key/value pairs only, so a Parse & apply drops every comment line.
  let comments = 0;
  text.split(/\r?\n/).forEach((line, index) => {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("%") || trimmed.startsWith("#") || trimmed === "'") {
      if (trimmed.startsWith("%") || trimmed.startsWith("#")) comments += 1;
      return;
    }
    const clean = line.split("#")[0].trim();
    const match = clean.match(/^(\S+)\s+(.+)$/);
    if (!match) {
      messages.push({ type: "warn", text: `Line ${index + 1} could not be parsed: ${trimmed}` });
      return;
    }
    const key = match[1].toLowerCase();
    if (seen.has(key)) messages.push({ type: "warn", text: `Duplicate ${key} on line ${index + 1}; config keys are case-insensitive and the last value wins.` });
    seen.add(key);
    values[key] = canonicalConfigValue(key, match[2]);
  });
  if (comments) {
    messages.push({
      type: "",
      text: `${comments} comment line${comments === 1 ? "" : "s"} were read but are not stored; Regenerate text will not bring them back.`
    });
  }
  return { values, messages };
}

// A preset source is a config for one dataset, and the block may be pointed at
// another, so only the recipe -- architecture, optimizer, precision, memory
// switches -- travels. These stay the block's own: every path (each path-valued
// key ends in one of these words), the closed-loop opt_* block, seeds, the
// epoch budget and its schedules, and the evaluation cadence.
const PRESET_SKIP = /(^|_)(dataset|modelpath|dir|path|file|mesh|geometry|sidecar|checkpoint|config)$|^opt_|seed$|(^|_)(training|warmup|freeze)_epochs?$|^ae_epochs$|_interval$/;
// ...and the data contract: which rows are state, conditions and node types,
// the rollout, what gets plotted, and the values tuned to one dataset
// (SDFFlow's kl_weight, swept per dataset). Copying input_var
// from another dataset is how the constant-target class of bug starts.
const PRESET_SKIP_KEYS = new Set([
  "model", "mode", "gpu_ids", "parallel_mode",
  "input_var", "output_var", "cond_var", "num_var", "edge_var", "feature_loss_weights",
  "use_node_types", "positional_features", "time_integration", "use_deformed_edge",
  "displacement_indices", "periodic_box", "augment_geometry", "std_noise",
  "infer_timesteps", "test_batch_idx", "plot_feature_idx", "write_preprocessing",
  "use_world_edges", "operator_dim", "dimension_tolerance", "out_of_bounds_policy",
  "sdf_source", "global_condition_features", "integration_weight_source", "split_group_attr",
  "field_start_row", "node_start", "node_end", "timesteps_reduced", "lc_data_type",
  "split_by_parent", "use_conditions", "condition_names",
  "kl_weight", "kl_warmup_start_frac", "inference_samples"
]);
// Sized to one mesh or grid: filled in only when the block has no value yet.
// FNO's grid and modes need one entry per spatial axis (ex9 is 2-D, ex10 3-D).
const PRESET_FILL_ONLY = new Set(["voronoi_clusters", "fno_grid_resolution", "fno_modes", "deeponet_sensor_resolution"]);
// A flat block has no cluster count to keep, and the source's is sized to the
// source's mesh: MGN-V's smallest config clusters ex1 into 4096 cells, more
// than ex9 has nodes. The fallback is the HI-MGN / BSMS preset's own ex9 value.
const PRESET_FALLBACK = { voronoi_clusters: "512, 64" };

// "1e-6" and "0.000001", or "3,4" and "3, 4", are one value; listing them as a
// change made the diff claim edits the preset does not make.
const presetTokens = value => String(value ?? "").trim().split(/[\s,]+/).filter(Boolean)
  .map(token => (Number.isFinite(Number(token)) ? String(Number(token)) : token.toLowerCase()));
function sameValue(left, right) {
  const a = presetTokens(left), b = presetTokens(right);
  return a.length > 0 && a.length === b.length && a.every((token, index) => token === b[index]);
}

function presetRecipe(sourceValues, current) {
  const recipe = {};
  Object.entries(sourceValues).forEach(([key, value]) => {
    if (PRESET_SKIP.test(key) || PRESET_SKIP_KEYS.has(key)) return;
    if (PRESET_FILL_ONLY.has(key)) {
      if (hasValue(current[key])) return;
      value = PRESET_FALLBACK[key] ?? value;
    }
    if (!sameValue(current[key], value)) recipe[key] = value;
  });
  return recipe;
}

export function presetOptions(modelId) {
  // "High performance" and "Low VRAM" read the largest and the smallest
  // checked-in train config for the route (PRESET_SOURCES). They used to be
  // "Studio defaults" -- the block's own starting values, which for MGN was
  // the flat recipe -- and a generic batch/AMP dict that set the same values
  // on every route whatever that route's configs actually run. MLP has no
  // checked-in config, so it keeps the Studio's own defaults.
  const sources = PRESET_SOURCES[modelId];
  const options = sources
    ? [["high_performance", `High performance (${sources.high.note})`], ["smoke", "Smoke test"], ["low_vram", `Low VRAM (${sources.low.note})`]]
    : [["repository", "Studio defaults"], ["smoke", "Smoke test"]];
  if (modelId === "meshgraphnets") options.push(["mgn_flat", "Flat MGN"], ["mgn_hi", "HI-MGN"], ["mgn_bsms", "BSMS-GNN"]);
  // No closed-loop optimization entries: those settings are the CAD
  // Generator's (its optimize rows default to the checked-in optimize config),
  // and a preset here set them on a block whose training never reads them.
  // No "sdfflow_full"" / "simulgen_full" entry: both fell through to the same
  // `{...model.defaults}` branch as "Studio defaults", so the menu offered the
  // same action under three names. The staged presets below each change a
  // different set of keys.
  if (modelId === "sdfflow") options.push(["sdfflow_vae", "VAE only"], ["sdfflow_fm", "Flow matching only"]);
  if (modelId === "simulgenvae") options.push(["simulgen_vae", "VAE only"], ["simulgen_lc", "LC only"], ["simulgen_reconstruct", "Reconstruct fields"]);
  // SAR's two stages; train_sar reads the VAE at vae_modelpath.
  if (modelId === "sar") options.push(["sar_vae", "VAE only"], ["sar_stage", "SAR stage only (needs trained VAE)"]);
  // LDGN's two stages; train_ldgn reads the VAE at vae_modelpath.
  if (modelId === "ldgn") options.push(["ldgn_vae", "VAE only"], ["ldgn_stage", "LDGN stage only (needs trained VAE)"]);
  return options;
}

export function openConfig(nodeId) {
  const node = state.nodes.find(item => item.id === nodeId);
  const spec = node && BLOCK_SPECS[node.type];
  if (!node || !spec?.isModel) return;
  node.config = normalizeConfigValues(node.config);
  applyGraphAutofill();
  // Reopening the sheet already showing this node (the diagnostics list's
  // "Show field" does exactly that) must not wipe the preflight verdict the
  // user is working through; a different node starts from a clean list.
  if (state.configNode !== nodeId) state.configMessages = [];
  state.configNode = nodeId;
  state.configSection = "Required";
  state.configSearch = "";
  $("#configSearch").value = "";
  $("#changedOnly").checked = false;
  $("#showInactive").checked = true;
  $("#configIcon").textContent = ICONS.model;
  $("#configTitle").textContent = `${spec.label} · full configuration`;
  $("#configSubtitle").textContent = `${MODEL_CATALOG[spec.modelId].keys.length} accepted keys · ${MODEL_CATALOG[spec.modelId].modes.length} modes · ${MODEL_CATALOG[spec.modelId].dataset}`;
  $("#configMode").innerHTML = blockModes(spec.modelId, node.config.mode).map(mode => `<option value="${mode}">${mode}</option>`).join("");
  $("#configMode").value = node.config.mode || MODEL_CATALOG[spec.modelId].modes[0];
  $("#configPreset").innerHTML = presetOptions(spec.modelId).map(([value, label]) => `<option value="${value}">${label}</option>`).join("");
  $("#configOverlay").classList.add("open");
  renderConfig();
}

export function renderConfig() {
  const node = state.nodes.find(item => item.id === state.configNode);
  if (!node) return;
  applyGraphAutofill();
  const spec = BLOCK_SPECS[node.type];
  const model = MODEL_CATALOG[spec.modelId];
  node.config = normalizeConfigValues(node.config);
  const configuredMode = String(node.config.mode || "").toLowerCase();
  const mode = model.modes.includes(configuredMode) ? configuredMode : $("#configMode").value || model.modes[0];
  $("#configMode").value = mode;
  node.config.model = spec.modelId;
  node.config.mode = mode;
  const required = requiredFor(spec.modelId, mode);
  const backendDefaults = backendDefaultsFor(spec.modelId, mode);
  const search = state.configSearch.toLowerCase().trim();
  const changedOnly = $("#changedOnly").checked;
  const showInactive = $("#showInactive").checked;
  const groups = Object.fromEntries(CONFIG_SECTIONS.map(section => [section, []]));
  model.keys.forEach(key => {
    const disposition = keyDisposition(spec.modelId, key, node.config);
    if (!showInactive && disposition !== "active") return;
    // Listing every unset opt_* key here is what made SDFFlow look like it
    // took a search budget; only a leftover value is shown, to be cleared.
    if (disposition === "generator" && !Object.hasOwn(node.config, key)) return;
    if (changedOnly && !Object.hasOwn(node.config, key)) return;
    if (search && !key.toLowerCase().includes(search)) return;
    groups[sectionFor(spec.modelId, key, required, node.config)].push(key);
  });
  // Studio bookkeeping keys are excluded here too: they are not config the user
  // typed, they are never sent to the launcher, and listing them as "rejected"
  // invites someone to go hunting for a problem that does not exist.
  Object.keys(node.config)
    .filter(key => !model.keys.includes(key) && !STUDIO_ONLY_KEYS.has(key))
    .forEach(key => {
      if (!showInactive) return;
      if (search && !key.toLowerCase().includes(search)) return;
      groups["Inactive / rejected"].push(key);
    });
  // Only offer sections that actually hold a key. An empty tab is still a tab:
  // clicking "Architecture / 0" on MLP or "Inactive / rejected / 0" on the mesh
  // routes opened a blank panel reading "0 visible keys" with nothing to say why.
  const populated = CONFIG_SECTIONS.filter(section => groups[section].length);
  if (!groups[state.configSection]?.length) state.configSection = populated[0] || "Required";

  $("#configSectionList").innerHTML = populated.map(section => `<button class="config-section-button${state.configSection === section ? " active" : ""}" data-config-section="${section}"><span>${section}</span><small>${groups[section].length}</small></button>`).join("");
  $$("[data-config-section]").forEach(button => button.addEventListener("click", () => {
    state.configSection = button.dataset.configSection;
    renderConfig();
  }));

  // A search spans every section. Filtering the search *within* the selected
  // section meant a key you had just typed the exact name of stayed invisible
  // whenever it lived elsewhere and the current section happened to hold some
  // other match: searching "modelpath" from "Data & output" showed
  // init_modelpath and hid `modelpath` itself, which sits in "Required".
  const visible = search
    ? CONFIG_SECTIONS.flatMap(section => groups[section])
    : groups[state.configSection];
  $("#configSectionTitle").textContent = search ? `Search: ${search}` : state.configSection;
  $("#configSectionMeta").textContent = search
    ? `${visible.length} matching keys across all sections · ${mode} mode`
    : `${visible.length} visible keys · ${mode} mode`;
  const automaticCount = autoFillCount(node);
  const defaultedRequiredCount = [...required].filter(key =>
    !Object.hasOwn(node.config, key) && Object.hasOwn(backendDefaults, key)
  ).length;
  $("#configBadges").innerHTML = `<span class="badge">${model.keys.length} accepted</span><span class="badge warn">${required.size} required</span>${defaultedRequiredCount ? `<span class="badge">${defaultedRequiredCount} backend-defaulted</span>` : ""}${automaticCount ? `<span class="badge auto">${automaticCount} graph-filled</span>` : ""}`;
  $("#schemaNote").innerHTML = `<strong>${model.keys.length} accepted keys</strong><br>All MethodSpec keys are present. Closed choices use dropdowns; paths, widths, lists, and open family values remain manual.<br><br>${spec.modelId === "simulgenvae" ? "The registered SimulGen route has separate VAE, LC, combined, and reconstruction requirements." : "Shared-family inactive and rejected keys remain visible for diagnostic honesty."}`;

  $("#configFields").innerHTML = visible.length ? visible.map(key => {
    const accepted = model.keys.includes(key);
    const disposition = accepted ? keyDisposition(spec.modelId, key, node.config) : "unknown";
    const set = Object.hasOwn(node.config, key);
    const requiredKey = required.has(key);
    const hasBackendDefault = !set && Object.hasOwn(backendDefaults, key);
    const backendDefault = hasBackendDefault ? backendDefaults[key] : "";
    const rejectedByPreflight = state.configRejectedNode === node.id && state.configRejectedField === key;
    const status = rejectedByPreflight || disposition === "removed" || disposition === "unknown" ? "rejected" : ["inactive", "generator"].includes(disposition) ? "inactive" : disposition === "runtime" ? "runtime" : hasBackendDefault ? "defaulted" : requiredKey ? "required" : set ? "set" : "optional";
    const value = set ? node.config[key] : "";
    const automatic = autoFillMeta(node, key);
    const choices = choicesFor(spec.modelId, key, node.config);
    const disabled = disposition === "removed" || disposition === "runtime";
    const unsetLabel = hasBackendDefault ? `backend default: ${backendDefault}` : "not set";
    const control = choices
      ? `<select class="config-control full-config-control" data-key="${escapeHtml(key)}"${disabled ? " disabled" : ""}><option value="">— ${escapeHtml(unsetLabel)} —</option>${choices.map(choice => `<option value="${escapeHtml(choice)}"${String(value).toLowerCase() === String(choice).toLowerCase() ? " selected" : ""}>${escapeHtml(choice)}</option>`).join("")}</select>`
      : `<input class="config-control full-config-control" data-key="${escapeHtml(key)}" value="${escapeHtml(value)}" placeholder="${hasBackendDefault ? `backend default: ${escapeHtml(backendDefault)}` : "manual value"}"${disabled ? " disabled" : ""}>`;
    // Why a key is dead outranks what the key means: the generic help for
    // message_passing_num reads as though the value still does something, which
    // is the whole reason nobody noticed the trainer ignores it under multiscale.
    const dispositionHelp = key === "message_passing_num" && disposition === "inactive"
      ? "Ignored while use_multiscale is True — the trainer prints this and uses mp_per_level for depth instead. Set use_multiscale False for this value to take effect."
      : spec.modelId === "meshgraphnets-v" && disposition === "inactive" && MGNV_COARSE_ONLY.includes(key) && !["local", "hybrid"].includes(String(node.config?.latent_type ?? "").trim().toLowerCase()) ? "Ignored with latent_type global (the default) — set latent_type local or hybrid for this value to take effect."
      : spec.modelId === "meshgraphnets-v" && disposition === "inactive" && ["prior_tf_heads", "prior_tf_dropout"].includes(key) ? "Ignored unless prior_arch is transformer."
      : spec.modelId === "meshgraphnets-v" && disposition === "inactive" && key === "lambda_mmd_g" ? "Ignored unless latent_type is hybrid and latent_reg is mmd — it weighs the hybrid z_g MMD."
      : spec.modelId === "meshgraphnets-v" && disposition === "inactive" && ["local_dropout", "local_warmup_epochs", "zg_anchor_weight"].includes(key) ? "Ignored unless latent_type is hybrid — it withholds z_l so that z_g has to carry the draw, which needs both."
      : spec.modelId === "meshgraphnets-v" && disposition === "inactive" && key === "posterior_max_std_g" ? "Ignored with latent_type local — it caps the std of z_g, which local does not have."
      : spec.modelId === "meshgraphnets-v" && disposition === "inactive" && key === "kl_weight" ? "Ignored unless latent_reg is kl — the default regularizer is mmd, weighted by lambda_mmd."
      : spec.modelId === "meshgraphnets-v" && disposition === "inactive" && key === "lambda_mmd" ? "Ignored with latent_reg kl — kl_weight weights the regularizer instead."
      : disposition === "unknown" ? "This key is not accepted by the selected model. Clear its value to remove it before running preflight again."
      : disposition === "removed" ? "Known by a shared diagnostic schema, but rejected for this selected model."
      : disposition === "inactive" ? "Accepted by the shared family schema but configures a different variant."
      : disposition === "generator" ? "A post-training setting, read only by the runs a CAD Generator launches: set it in that block's optimization rows. Clear it here — until then a CAD Generator with no value of its own for it still uses this one."
      : "";
    const baseHelp = dispositionHelp || HELP[key] || (choices
      ? "Pick one of the accepted values, or leave it unset to use the native default."
      : "No closed value set is published for this field, so it takes a manual value.");
    const help = automatic
      ? `Auto-filled from ${automatic.sourceLabel}: ${automatic.reason}. Edit it to keep a manual override, or clear it to follow the graph again.`
      : hasBackendDefault && disposition === "active"
        ? `${baseHelp} Backend default for ${mode}: ${backendDefault}; leave this unset to use it or enter a value to override it.`
        : baseHelp;
    return `<article class="config-card ${disposition === "generator" ? "inactive" : disposition}${automatic ? " graph-autofilled" : ""}${rejectedByPreflight ? " preflight-rejected" : ""}"><header class="config-card-head"><span class="config-key">${escapeHtml(key)}</span><span class="config-card-states">${automatic ? `<span class="config-status autofill">auto · ${escapeHtml(automatic.sourceLabel)}</span>` : ""}<span class="config-status ${status}">${status}</span></span></header>${control}<p class="config-help">${escapeHtml(help)}</p></article>`;
  }).join("") : `<div class="inspect-empty" style="height:auto;grid-column:1/-1"><p>No keys match this filter.</p></div>`;

  $$(".full-config-control").forEach(control => control.addEventListener("change", () => {
    snapshot();
    if (control.value === "") delete node.config[control.dataset.key];
    else node.config[control.dataset.key] = control.value;
    markManualConfigValue(node, control.dataset.key, control.value);
    applyGraphAutofill();
    if (state.configRejectedNode === node.id && state.configRejectedField === control.dataset.key) {
      state.configRejectedNode = null;
      state.configRejectedField = null;
    }
    $("#savedState").textContent = "Unsaved changes";
    $("#configRaw").value = rawConfig(node.config, model.keys);
    renderConfig();
  }));

  $("#configRaw").value = rawConfig(node.config, model.keys);
  const missing = [...required].filter(key =>
    (!Object.hasOwn(node.config, key) || node.config[key] === "")
    && !Object.hasOwn(backendDefaults, key)
  );
  // Same exclusion as rawConfig: the Studio's own bookkeeping keys are never
  // emitted, so warning that they "will fail preflight" was false -- and the
  // authoritative preflight beside it disagreed, reporting 0 errors.
  const unknown = Object.keys(node.config)
    .filter(key => !model.keys.includes(key) && !STUDIO_ONLY_KEYS.has(key));
  const conditional = conditionallyMissing(spec.modelId, node.config);
  const diagnostics = [
    { type: "", text: `${model.keys.length} accepted keys loaded; ${Object.keys(node.config).length} currently set.` },
    ...(missing.length ? [{ type: "warn", text: `Missing required for ${mode}: ${missing.join(", ")}` }] : [{ type: "", text: `All required ${mode} keys have explicit values or published backend defaults.` }]),
    ...conditional,
    // CFG-UNKNOWN-001 is a WARNING: the key is still emitted and the run still
    // launches, unless --strict promotes it. Saying "will fail preflight" was
    // contradicted by the preflight button directly below it.
    ...(unknown.length ? [{ type: "warn", text: `Not accepted by this route (CFG-UNKNOWN-001 warning; blocking only under strict preflight): ${unknown.join(", ")}` }] : []),
    ...state.configMessages
  ];
  // A diagnostic that names a field gets a jump button. The machinery already
  // existed for the runtime drawer (jumpToFailingField); the sheet's own
  // preflight was the one place that named a key and offered no way to reach it.
  $("#configDiagnostics").innerHTML = diagnostics.map(item => `<div class="diagnostic ${item.type}"><i></i><span>${escapeHtml(item.text)}</span>${item.field && model.keys.includes(String(item.field).toLowerCase()) ? `<button class="button small" data-jump-field="${escapeHtml(item.field)}">Show field</button>` : ""}</div>`).join("");
  $$("[data-jump-field]").forEach(button => button.addEventListener("click", () => {
    jumpToFailingField(node.id, button.dataset.jumpField);
  }));
}

export async function applyPreset() {
  const node = state.nodes.find(item => item.id === state.configNode);
  if (!node) return;
  const spec = BLOCK_SPECS[node.type];
  const model = MODEL_CATALOG[spec.modelId];
  const preset = $("#configPreset").value;
  if (preset === "smoke" && spec.modelId === "simulgenvae") {
    if (!requireRuntime()) return;
    if (!window.confirm("Create a tiny fixed-geometry HDF5 and condition CSV under studio/runtime, then load a one-epoch CPU SimulGen VAE config? This fixture exercises real code but is not scientific evidence.")) return;
    try {
      const fixture = await apiRequest("/api/simulgen/smoke-fixture", { method: "POST", body: {} });
      const parsed = parseConfig(fixture.config);
      snapshot();
      node.config = { ...parsed.values };
      const overridden = retainExplicitConfig(node);
      $("#configMode").value = fixture.mode;
      state.configSection = "Required";
      state.configMessages = [
        { type: "", text: `Runnable smoke fixture created: ${fixture.dataset}` },
        { type: "warn", text: fixture.note },
        ...overrideMessage(overridden)
      ];
      $("#savedState").textContent = "Runnable smoke config · not scientific evidence";
      renderConfig();
      toast("Created and loaded a real one-epoch SimulGen smoke configuration.");
    } catch (error) {
      toast(`Could not create SimulGen smoke fixture: ${error.message}`, "error");
    }
    return;
  }
  let values = {};
  let source = null;
  const overlaid = [];
  if (preset === "repository") values = { ...model.defaults };
  if (preset === "smoke") values = {
    training_epochs: "2", batch_size: "1", vae_training_epochs: "2", lc_training_epochs: "2", fm_training_epochs: "2",
    vae_batch_size: "1", lc_batch_size: "2", fm_batch_size: "2", test_max_batches: "1", num_test_shapes: "2",
    sar_training_epochs: "2", sar_batch_size: "1", ldgn_training_epochs: "2", ldgn_batch_size: "1"
  };
  if (preset === "high_performance" || preset === "low_vram") {
    source = PRESET_SOURCES[spec.modelId]?.[preset === "high_performance" ? "high" : "low"];
    if (!source) return;
    if (!requireRuntime()) return;
    try {
      const payload = await apiRequest(`/api/config?path=${encodeURIComponent(source.path)}`);
      values = presetRecipe(parseConfig(payload.text).values, node.config);
    } catch (error) {
      toast(`Could not load ${source.path}: ${error.message}`, "error");
      return;
    }
    // The smallest checked-in MGN-V configs still train at
    // batch 16 and roll out 16 trajectories at once (inference_batch_size, read only
    // by their rollout, so it changes memory and speed, never the result).
    // SDFFlow and SimulGen-VAE train their stages with vae_/fm_/lc_batch_size,
    // taken as the source file has them.
    if (preset === "low_vram" && !["sdfflow", "simulgenvae"].includes(spec.modelId)) {
      const floors = spec.modelId === "meshgraphnets-v" ? ["batch_size", "inference_batch_size"] : ["batch_size"];
      floors.forEach(key => {
        const current = values[key] ?? node.config[key];
        if (Number(current) > 1) {
          values[key] = "1";
          overlaid.push(`${key} 1`);
        }
      });
    }
  }
  // Only the switch: coarsening_type is inert on a flat run, and "none" is not
  // one of the values the spec accepts, so writing it made the sheet show an
  // illegal value in a dropdown that cannot represent it.
  if (preset === "mgn_flat") values = { use_multiscale: "False" };
  // MGN-MULTI-REQ makes voronoi_clusters and mp_per_level mandatory the moment
  // use_multiscale is True -- for bfs as well -- and mp_per_level must hold
  // 2*levels+1 entries. Emitting only the three switches left every multiscale
  // preset four errors deep in preflight, with the two missing keys carrying no
  // "required" badge anywhere in the sheet to hint at it. These mirror the
  // checked-in configs/MeshGraphNets/deterministic/ex9 pair, which are known to run.
  if (preset === "mgn_hi") values = {
    use_multiscale: "True", coarsening_type: "voronoi_seedmean", multiscale_levels: "2",
    voronoi_clusters: "512, 64", mp_per_level: "4, 6, 8, 6, 4"
  };
  if (preset === "mgn_bsms") values = {
    use_multiscale: "True", coarsening_type: "bfs", multiscale_levels: "2",
    voronoi_clusters: "512, 64", mp_per_level: "4, 6, 8, 6, 4"
  };
  if (preset === "sdfflow_vae") values = { mode: "train_vae" };
  if (preset === "sdfflow_fm") values = { mode: "train_fm" };
  if (preset === "sar_vae") values = { mode: "train_vae" };
  if (preset === "sar_stage") values = { mode: "train_sar" };
  if (preset === "ldgn_vae") values = { mode: "train_vae" };
  if (preset === "ldgn_stage") values = { mode: "train_ldgn" };
  if (preset === "simulgen_vae") values = { mode: "train_vae", training_epochs: model.defaults.vae_training_epochs, batch_size: model.defaults.vae_batch_size, learningr: model.defaults.vae_learningr };
  if (preset === "simulgen_lc") values = { mode: "train_lc", training_epochs: model.defaults.lc_training_epochs, batch_size: model.defaults.lc_batch_size, learningr: model.defaults.lc_learningr };
  if (preset === "simulgen_reconstruct") values = { mode: "reconstruct", batch_size: "16", output_dir: "../../output/simulgenvae/ex1/reconstruct" };
  // A preset is shared across routes, so it names keys some routes do not own
  // (inference_batch_size on deterministic MGN) or have retired. Writing those put an
  // inactive or removed key into the config -- the removed ones are preflight
  // ERRORS -- so only keys this route actively reads are applied.
  values = Object.fromEntries(Object.entries(values).filter(([key]) => model.keys.includes(key) && keyDisposition(spec.modelId, key, { ...node.config, ...values }) === "active"));
  const changes = Object.entries(values).filter(([key, value]) => String(node.config[key] ?? "") !== String(value));
  if (!changes.length) {
    toast("Preset already matches the current configuration.");
    return;
  }
  const lines = changes.map(([key, value]) => `${key} → ${value}`);
  const count = lines.length;
  const preview = lines.slice(0, 9).join("\n");
  const origin = source
    ? `Recipe from ${source.path}${overlaid.length ? `, then ${overlaid.join(", ")}` : ""}. Paths, seeds, epochs, the data contract and mesh-sized values stay as they are.\n\n`
    : "";
  if (!window.confirm(`${origin}Apply ${count} preset changes?\n\n${preview}${count > 9 ? "\n…" : ""}\n\nOther manual values are preserved.`)) return;
  snapshot();
  Object.assign(node.config, values);
  if (values.mode) $("#configMode").value = values.mode;
  const label = presetOptions(spec.modelId).find(([value]) => value === preset)?.[1] || preset;
  state.configMessages = [{ type: "", text: `Applied ${label} with ${count} explicit changes${source ? ` from ${source.path}` : ""}.` }];
  $("#savedState").textContent = "Unsaved changes";
  renderConfig();
}

export async function loadConfigExample(modelId, path) {
  try {
    const payload = await apiRequest(`/api/config?path=${encodeURIComponent(path)}`);
    const parsed = parseConfig(payload.text);
    const type = `model.${modelId}`;
    if (!BLOCK_SPECS[type]) {
      toast(`${modelId} is a tool route; its config can be inspected from the checked-in file but it is not a trainable model block.`, "warn");
      return;
    }
    let node = state.nodes.find(item => item.type === type);
    if (!node) {
      addBlock(type);
      node = state.nodes.find(item => item.id === state.selectedNode);
    }
    snapshot();
    node.config = { ...parsed.values };
    const overridden = retainExplicitConfig(node);
    node.loadedConfigPath = path;
    closeOverlay("studioOverlay");
    selectNode(node.id);
    openConfig(node.id);
    state.configMessages = [
      { type: "", text: `Loaded checked-in configuration: ${path}` },
      ...parsed.messages,
      ...overrideMessage(overridden)
    ];
    renderConfig();
    toast(`Loaded ${path} into the real ${modelId} block.`);
  } catch (error) {
    toast(`Could not load config: ${error.message}`, "error");
  }
}

/** Formats /api/config/explain's bucketed response as diagnostic-style lines, mirroring `--explain-config`. */
export function explainMessages(payload) {
  if (!payload || payload.error) {
    return [{ type: "error", text: payload?.error || "Explain-config did not return a result." }];
  }
  const list = (title, names) => `${title} (${names.length}): ${names.length ? names.join(", ") : "<none>"}`;
  return [
    { type: "", text: `Route: ${payload.route ? `${payload.route.model} · ${payload.route.mode}` : "not resolved"}` },
    { type: "", text: list("Required and present", payload.required_present) },
    { type: payload.required_missing.length ? "error" : "", text: list("Required and missing", payload.required_missing) },
    { type: payload.recommended_missing.length ? "warn" : "", text: list("Recommended but missing", payload.recommended_missing) },
    { type: "", text: list("Not explicit; published default applies", payload.optional_defaulted) },
    { type: payload.inactive_or_removed.length ? "warn" : "", text: list("Inactive/ignored/removed for this model", payload.inactive_or_removed) },
    { type: "", text: list("Checkpoint-owned or checkpoint-validated", payload.checkpoint_owned) },
    { type: payload.unknown_keys.length ? "warn" : "", text: list("Unknown keys", payload.unknown_keys) },
    { type: payload.malformed_lines.length ? "error" : "", text: `Malformed lines (${payload.malformed_lines.length}): ${payload.malformed_lines.length ? payload.malformed_lines.map(item => `line ${item.line}`).join(", ") : "<none>"}` }
  ];
}

export async function configureViaLlm() {
  const node = state.nodes.find(item => item.id === state.configNode);
  if (!node || !requireRuntime()) return;
  const instruction = window.prompt("Describe the change you want the LLM to make to this configuration:");
  if (!instruction || !instruction.trim()) return;
  const modelId = BLOCK_SPECS[node.type].modelId;
  const text = `${rawConfig(node.config, MODEL_CATALOG[modelId].keys)}\n`;
  if (!window.confirm(
    `Send this block's complete ${text.split("\n").filter(Boolean).length}-line configuration and your instruction to the LLM endpoint configured under System?\n\n` +
    "Paths, dataset names, checkpoint locations, and every configured value in this block are included."
  )) return;
  const button = $("#llmConfigure");
  const original = button.textContent;
  button.disabled = true;
  button.textContent = "Asking LLM…";
  try {
    const result = await apiRequest("/api/llm/configure", {
      method: "POST",
      body: { config_text: text, instruction: instruction.trim() }
    });
    const preview = result.text.length > 700 ? `${result.text.slice(0, 700)}\n…` : result.text;
    if (!window.confirm(`Apply the LLM's updated configuration for this block?\n\n${preview}`)) {
      toast("LLM suggestion discarded.");
      return;
    }
    const parsed = parseConfig(result.text);
    snapshot();
    node.config = { ...parsed.values, model: modelId, mode: parsed.values.mode || node.config.mode };
    const overridden = retainExplicitConfig(node);
    state.configMessages = [
      { type: "", text: `LLM applied instruction: ${instruction.trim()}` },
      ...parsed.messages,
      ...overrideMessage(overridden)
    ];
    $("#configMode").value = node.config.mode;
    $("#savedState").textContent = "Unsaved changes · LLM edited";
    renderConfig();
    toast("LLM updated the configuration. Review it before saving.");
  } catch (error) {
    toast(`LLM configure failed: ${error.message}`, "error");
  } finally {
    button.disabled = false;
    button.textContent = original;
  }
}

/**
 * Selects the block behind a failed-preflight diagnostic and, for a model
 * block, opens its full config editor scrolled to the exact failing field so
 * a rejected run can be fixed immediately instead of hunting for it.
 */
export function jumpToFailingField(nodeId, field) {
  const node = state.nodes.find(item => item.id === nodeId);
  if (!node) return;
  selectNode(nodeId);
  const spec = BLOCK_SPECS[node.type];
  if (!spec?.isModel && field) {
    // An execution block (CAD Generator, Inference) runs its model block's
    // config with its own rows laid over it. A failing key it shows is fixed
    // in its inspector row; one it does not show lives in that model block.
    const key = String(field).toLowerCase();
    const control = document.querySelector(`#inspectorContent .inspector-config[data-key="${CSS.escape(key)}"]`);
    const row = control?.closest(".form-row");
    if (row) {
      // "More optimization settings" is collapsed by default.
      const fold = row.closest("details");
      if (fold) fold.open = true;
      row.scrollIntoView({ block: "center", behavior: "smooth" });
      row.classList.add("field-flash");
      control.focus();
      setTimeout(() => row.classList.remove("field-flash"), 1800);
      return;
    }
    const modelEdge = state.edges.find(edge => edge.toNode === nodeId && edge.toPort === "model");
    const modelNode = modelEdge && state.nodes.find(item => item.id === modelEdge.fromNode);
    const modelSpec = modelNode && BLOCK_SPECS[modelNode.type];
    if (modelSpec?.isModel && MODEL_CATALOG[modelSpec.modelId]?.keys.includes(key)) {
      jumpToFailingField(modelNode.id, key);
      return;
    }
  }
  if (!spec?.isModel || !field) {
    toast(field ? `Selected the failing block for "${field}".` : "Selected the failing block.", "warn");
    return;
  }
  field = String(field).toLowerCase();
  const modelId = spec.modelId;
  const model = MODEL_CATALOG[modelId];
  openConfig(nodeId);
  state.configRejectedNode = nodeId;
  state.configRejectedField = field;
  const mode = node.config.mode || model.modes[0];
  const required = requiredFor(modelId, mode);
  state.configSearch = "";
  $("#configSearch").value = "";
  state.configSection = model.keys.includes(field) ? sectionFor(modelId, field, required, node.config) : "Inactive / rejected";
  renderConfig();
  requestAnimationFrame(() => {
    const control = document.querySelector(`.full-config-control[data-key="${CSS.escape(field)}"]`);
    const card = control?.closest(".config-card");
    if (!card) {
      toast(`Opened ${modelId} configuration; "${field}" is not a listed key.`, "warn");
      return;
    }
    card.scrollIntoView({ block: "center", behavior: "smooth" });
    card.classList.add("field-flash");
    control.focus();
    setTimeout(() => card.classList.remove("field-flash"), 1800);
  });
}

export async function explainConfig() {
  const node = state.nodes.find(item => item.id === state.configNode);
  if (!node || !requireRuntime()) return null;
  const modelId = BLOCK_SPECS[node.type].modelId;
  const text = `${rawConfig(node.config, MODEL_CATALOG[modelId].keys)}\n`;
  const result = await apiRequest("/api/config/explain", {
    method: "POST",
    allowError: true,
    body: {
      config: text,
      label: `${modelId}-${node.config.mode || "config"}`,
      skip_filesystem: true,
      skip_native: true,
      skip_environment: true
    }
  });
  return result;
}
