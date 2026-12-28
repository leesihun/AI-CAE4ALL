import { keys } from "./text.js";

export const ICONS = {
  cad: "⌑",
  data: "▤",
  parameters: "☷",
  model: "◇",
  prepare: "◈",
  run: "▶",
  optimize: "▥",
  evaluate: "≋",
  output: "⇩",
  docs: "▧",
  system: "◉",
  artifact: "▣"
};

export const TYPE_META = {
  geometry: { color: "#4c7f71", label: "geometry" },
  dataset: { color: "#3c7193", label: "HDF5 dataset" },
  parameters: { color: "#b0713f", label: "design parameters" },
  checkpoint: { color: "#795991", label: "saved model" },
  field: { color: "#b6534d", label: "field / response" },
  candidates: { color: "#708a38", label: "CAD candidates" },
  metrics: { color: "#1f7c66", label: "metrics" },
  report: { color: "#7a6946", label: "report" },
  artifact: { color: "#68736e", label: "artifact" },
  endpoint: { color: "#4d6874", label: "endpoint" }
};

export const KEY_CATALOGS = {
  mlp: keys(`activation batch_size checkpoint_interval dataset_dir dropout ema_decay gpu_ids hidden_layers infer_dataset inference_output_dir input_normalization input_var learningr log_file_dir loss max_grad_norm mode model modelpath norm num_workers output_activation output_normalization output_var prefetch_factor split_seed training_epochs use_amp use_compile use_ema val_interval warmup_epochs weight_decay`),
  meshgraphnets: keys(`alpha_recon augment_geometry batch_size beta_aux coarse_cache_per_worker coarse_world_edges coarsening_type cond_var dataset_dir display_testset display_trainset edge_var ema_decay eval_dataset feature_loss_weights fit_latent_gmm free_bits gmm_components gmm_covariance_type gmm_reg_covar gpu_ids grad_accum_steps hierarchy_cache_build_workers hierarchy_cache_dir hierarchy_cache_keep hierarchy_cache_wait_timeout histogram_bins histogram_clip_quantile infer_dataset infer_timesteps inference_output_dir init_modelpath input_var lambda_det lambda_kl lambda_mmd latent_dim learned_interpolation learningr log_file_dir make_histogram message_passing_num mmd_bandwidth mode model modelpath mp_per_level multiscale_levels noise_gamma noise_std_ratio num_vae_samples inference_samples num_workers num_z output_var parallel_mode pin_memory pipeline_microbatches plot_feature_idx pool_heads pool_type positional_features posterior_min_std prefetch_factor prior_batch_size prior_cov_rank prior_diagnose_interval prior_epochs prior_family prior_fm_steps prior_hidden_dim prior_kl_reg_weight prior_learningr prior_loss_type prior_mc_samples prior_min_std prior_mixture_components prior_mp_layers prior_nll_weight prior_num_workers prior_temperature prior_type prior_val_interval profile_batches recon_loss resume_prior show_histogram split_seed static_cache_per_worker std_noise test_batch_idx test_interval test_max_batches time_integration train_conditional_prior train_eval_subset_size training_epochs training_seed unpool_type use_amp use_checkpointing use_compile use_conditional_prior use_ema use_multiscale use_node_types use_parallel_stats use_vae use_world_edges inference_batch_size inference_batch_size_max inference_batch_size_min inference_batch_vram_fraction vae_graph_aware vae_latent_dim vae_mp_layers vae_encoder_mp_layers vae_valid_prior_samples val_interval voronoi_branches voronoi_clusters warmup_epochs weight_decay world_edge_backend world_max_num_neighbors world_radius_multiplier`),
  meshgraphnetsV: keys(`alpha_prior_max alpha_recon augment_geometry batch_size best_by beta_aux bipartite_unpool coarse_world_edges coarsening_type cond_var dataset_dir display_testset display_trainset edge_var ema_decay eval_dataset feature_loss_weights fit_latent_gmm free_bits gmm_components gmm_covariance_type gmm_reg_covar gpu_ids grad_accum_steps hierarchy_cache_build_workers hierarchy_cache_dir hierarchy_cache_keep hierarchy_cache_wait_timeout hierarchy_seed hierarchy_variants histogram_bins histogram_clip_quantile infer_dataset infer_timesteps inference_output_dir input_var lambda_det lambda_kl lambda_mmd latent_dim latent_inflation learningr log_file_dir make_histogram message_passing_num mmd_bandwidth mmd_gather_ranks mode model modelpath mp_per_level multiscale_levels noise_gamma noise_std_ratio inference_samples num_workers num_z output_var parallel_mode pin_memory pipeline_microbatches plot_feature_idx positional_encoding positional_features posterior_min_std prefetch_factor prior_cov_rank prior_family prior_fm_solver prior_fm_steps prior_freeze_epoch prior_grad_to_encoder prior_hidden_dim prior_kl_reg_weight prior_min_std prior_mixture_components prior_mp_layers prior_nll_weight prior_temperature prior_type pv_channel recon_loss residual_scale save_rollouts show_histogram split_seed static_cache_per_worker std_noise test_batch_idx test_interval test_max_batches time_integration training_epochs use_amp use_checkpointing use_compile use_conditional_prior use_ema use_multiscale use_node_types use_parallel_stats use_vae use_world_edges val_batch_size inference_batch_size inference_batch_size_max inference_batch_size_min inference_batch_vram_fraction vae_graph_aware vae_latent_dim vae_encoder_mp_layers vae_valid_prior_samples val_interval voronoi_clusters warmup_epochs weight_decay world_edge_backend world_max_num_neighbors world_radius_multiplier z_conditioning`),
  operator: keys(`_ddp_port _pin_memory augment_geometry batch_size checkpoint_interval coarse_cache_per_worker coarse_world_edges coarsening_type cond_var coordinate_normalization dataset_dir deeponet_activation deeponet_basis_dim deeponet_branch_depth deeponet_branch_source deeponet_hidden_channels deeponet_max_branch_params deeponet_multi_output deeponet_sensor_resolution deeponet_trunk_depth dimension_tolerance display_testset display_trainset edge_var ema_decay feature_loss_weights fno_grid_resolution fno_hidden_channels fno_layers fno_modes fno_norm fno_use_channel_mlp fno_variant free_bits global_condition_features gpu_ids grad_accum_steps grid_padding infer_dataset infer_query_chunk_size infer_timesteps inference_output_dir input_var integration_weight_source lambda_det lambda_kl lambda_mmd latent_dim learningr log_dir log_file_dir max_grad_norm message_passing_num mode model modelpath mp_per_level multiscale_levels noise_gamma noise_std_ratio num_node_types num_timesteps num_workers operator_dim out_of_bounds_policy output_var parallel_mode pipeline_microbatches plot_feature_idx point_branch_merge point_condition_depth point_feature_dim point_hidden_channels point_output_activation point_refiner_depth point_resample_each_epoch point_sampling point_sensor_count point_siren_omega0 point_trunk_depth point_variant pointnet_activation pointnet_depth pointnet_norm positional_features posterior_min_std prefetch_factor profile_batches sdf_sidecar sdf_source split_seed std_noise test_batch_idx test_interval test_max_batches time_integration train_eval_subset_size train_query_chunk_size training_epochs use_amp use_checkpointing use_compile use_ema use_multiscale use_node_types use_parallel_stats use_vae use_world_edges vae_graph_aware vae_latent_dim vae_mp_layers vae_encoder_mp_layers val_interval voronoi_clusters warmup_epochs weight_decay world_edge_backend world_max_num_neighbors world_radius_multiplier write_preprocessing`),
  transolver: keys(`amortized_cache_nodes amortized_query_nodes amortized_training attention_kernel augment_geometry batch_size chunk_size coarse_world_edges coarsening_type cond_var coordinate_normalization dataset_dir display_trainset dropout edge_var ema_decay feature_loss_weights gpu_ids grad_accum_steps infer_chunk_size infer_dataset infer_mode infer_timesteps inference_output_dir input_var latent_dim learningr log_file_dir max_grad_norm max_train_batches max_val_batches message_passing_num mlp_ratio mode model modelpath mp_per_level multiscale_levels noise_gamma num_heads num_layers num_workers output_var parallel_mode positional_features prefetch_factor slice_num small_output_init split_seed std_noise temperature_init temperature_max temperature_min test_batch_idx test_interval test_max_batches time_integration training_epochs use_amp use_checkpointing use_compile use_ema use_multiscale use_node_types use_parallel_stats use_world_edges val_interval voronoi_clusters warmup_epochs weight_decay world_edge_backend world_max_num_neighbors world_radius_multiplier write_preprocessing write_test_predictions`),
  sdfflow: keys(`alpha batch_size candidate_multiplier cfg_scale clamp_dist cond_dropout cond_values condition_clip condition_names condition_ood_policy dataset_dir decoder_heads decoder_hidden decoder_layers decoder_type deterministic_warmup_epochs eikonal_weight ema_decay encode_batch_size encoder_blocks encoder_dim encoder_heads encoder_self_attention fm_arch fm_batch_size fm_blocks fm_cond_hidden fm_ema_decay fm_heads fm_hidden fm_latent_draws fm_learningr fm_log_file_dir fm_mc_resolution_test fm_modelpath fm_num_test_shapes fm_num_workers fm_test_interval fm_time_logit_mean fm_time_logit_std fm_time_sampling fm_training_epochs fm_use_amp fm_use_ema fm_val_interval fm_warmup_epochs fm_weight_decay fourier_bands fsdp_min_params gpu_ids hybrid_grad_points init_vae_modelpath input_mesh kl_warmup_epochs kl_weight latent_clip latent_dim latent_tokens learningr log_file_dir max_condition_z mc_resolution mc_resolution_test min_condition_std mode model normal_weight num_encoder_points num_query_points num_samples num_test_shapes num_workers ode_steps output_dir overfit_all_shapes overfit_num_shapes parallel_mode pipeline_log_file plot_dpi plot_max_faces posterior_noise_max_scale posterior_noise_warmup_epochs sample_index_a sample_index_b seed skip_completed_stages source_num_samples split_seed surface_weight test_interval training_epochs use_amp use_conditions use_ema vae_batch_size vae_ema_decay vae_learningr vae_log_file_dir vae_mc_resolution_test vae_modelpath vae_num_test_shapes vae_num_workers vae_test_interval vae_training_epochs vae_use_amp vae_use_ema vae_val_interval vae_warmup_epochs vae_weight_decay val_interval warmup_epochs weight_decay opt_subspace_dim opt_subspace_seed opt_condition_dims opt_latent_range opt_shell_scale opt_budget opt_popsize opt_sigma0 opt_baseline_size opt_screen_batch opt_load_cases opt_length_scale opt_stress_percentile opt_mesh_size_max opt_target_faces opt_material_e opt_material_nu opt_material_rho opt_yield_stress opt_stress_margin opt_disp_margin opt_stress_weight opt_disp_weight opt_vertical_disp_max opt_verify_resolution opt_verify_target_faces opt_verify_mesh_size_max opt_analysis opt_surrogate_checkpoint opt_surrogate_config opt_surrogate_python opt_surrogate_target_nodes opt_fea_verify`),
  simulgenvae: keys(`alpha batch_size beta_target cond_var dataset_dir ema_decay field_start_row gpu_ids init_beta_divisor init_vae_modelpath kl_warmup_epochs kl_warmup_start_frac latent_dim latent_dim_end lc_batch_size lc_data_type lc_dropout lc_ema_decay lc_filter lc_learningr lc_log_file_dir lc_modelpath lc_num_workers lc_training_epochs lc_use_amp lc_use_ema lc_warmup_epochs lc_weight_decay learningr load_all log_file_dir loss_type mode model network_size node_end node_start num_filter_enc num_var num_workers output_dir parallel_mode param_data_type param_dir pipeline_log_file plot_mode recon_iter skip_completed_stages split_seed timesteps_reduced training_epochs use_amp use_ema use_spatial_attention vae_batch_size vae_ema_decay vae_learningr vae_log_file_dir vae_modelpath vae_num_workers vae_training_epochs vae_use_amp vae_use_ema vae_warmup_epochs vae_weight_decay val_interval warmup_epochs weight_decay`),
  // ai_cae4all/specs/ab_upt.py known_keys (incl. the foreign keys it rejects, marked by AB_UPT_REJECTED).
  ab_upt: keys(`amortized_cache_nodes amortized_query_nodes amortized_training anchor_infer_nodes anchor_nodes attention_kernel augment_geometry batch_size branch_specific_blocks chunk_size coarse_world_edges coarsening_type cond_var coordinate_normalization coordinate_scale cross_branch_blocks dataset_dir decoder_norm display_testset display_trainset dropout edge_var ema_decay feature_loss_weights geometry_blocks geometry_neighbor_selection geometry_neighbors geometry_radius geometry_supernodes gpu_ids grad_accum_steps infer_chunk_size infer_dataset infer_mode infer_timesteps inference_output_dir input_var latent_dim learningr log_file_dir max_grad_norm max_train_batches max_val_batches message_passing_num min_learningr mlp_ratio mode model modelpath mp_per_level multiscale_levels noise_gamma num_heads num_layers num_workers optimizer output_var parallel_mode plot_feature_idx positional_features prefetch_factor query_nodes resume_interval_minutes resume_training slice_num small_output_init split_group_attr split_seed std_noise surface_node_types temperature_init temperature_max temperature_min test_batch_idx test_interval test_max_batches time_integration train_ratio training_epochs use_amp use_checkpointing use_compile use_ema use_multiscale use_node_types use_parallel_stats use_world_edges val_interval voronoi_clusters warmup_epochs weight_decay world_edge_backend world_max_num_neighbors world_radius_multiplier write_preprocessing write_test_predictions`),
  // ai_cae4all/specs/sar.py SAR_KEYS + RESUME_KEYS.
  sar: keys(`cond_var dataset_dir dense_attention display_testset display_trainset draws_per_epoch edge_attr_r eval_dataset gpu_ids grad_clip histogram_bins histogram_clip_quantile infer_dataset inference_output_dir log_file_dir make_histogram mode model modelpath num_samples num_workers output_var resume_interval_minutes resume_training sample_batch_size sample_scope sample_seed sample_steps sar_batch_size sar_d_model sar_dropout sar_grad_accum sar_learningr sar_log_file_dir sar_lr_factor sar_lr_patience sar_lr_threshold sar_noise_std sar_num_ar_layers sar_num_cond_layers sar_num_heads sar_num_iters sar_num_sampler_layers sar_num_slices sar_sampler_batch_size sar_training_epochs save_rollouts show_histogram split_group_attr split_seed spread_channel spread_label spread_stat target_scaling test_interval training_seed use_checkpointing use_node_types vae_batch_size vae_d_model vae_dropout vae_grad_accum vae_kl_weight vae_latent_features vae_learningr vae_log_file_dir vae_lr_factor vae_lr_patience vae_lr_threshold vae_modelpath vae_noise_std vae_num_layers vae_training_epochs val_draws_per_geometry val_interval viz_num_samples`),
  // ai_cae4all/specs/ldgn.py LDGN_KEYS + RESUME_KEYS.
  ldgn: keys(`cond_var dataset_dir display_testset display_trainset draws_per_epoch edge_attr_r eval_dataset gpu_ids grad_clip histogram_bins histogram_clip_quantile infer_dataset inference_output_dir ldgn_aggr ldgn_batch_size ldgn_depths ldgn_diffusion_steps ldgn_dropout ldgn_fnns_depth ldgn_fnns_width ldgn_grad_accum ldgn_lambda_vlb ldgn_learnable_variance ldgn_learningr ldgn_log_file_dir ldgn_lr_factor ldgn_lr_patience ldgn_lr_threshold ldgn_schedule ldgn_step_sampler ldgn_training_epochs log_file_dir make_histogram mode model modelpath num_samples num_workers output_var rel_pos_ratios resume_interval_minutes resume_training sample_batch_size sample_scope sample_seed sample_step_schedule sample_steps save_rollouts show_histogram split_group_attr split_seed spread_channel spread_label spread_stat target_scaling test_interval training_seed use_checkpointing use_node_types vae_aggr vae_batch_size vae_depths vae_dropout vae_fnns_depth vae_fnns_width vae_grad_accum vae_kl_reg vae_latent_features vae_learningr vae_log_file_dir vae_lr_factor vae_lr_patience vae_lr_threshold vae_modelpath vae_norm_latents vae_training_epochs val_draws_per_geometry val_interval viz_num_samples`)
};

// Periodic training visualization, added to every method that trains. The mesh
// routes already carried display_testset/plot_feature_idx; these are the routes
// that gained a picture of their own (parity plots, field reconstruction,
// generated-shape strips).
KEY_CATALOGS.transolver = [...new Set([...KEY_CATALOGS.transolver,
  "display_testset", "plot_feature_idx"])].sort();
KEY_CATALOGS.mlp = [...new Set([...KEY_CATALOGS.mlp,
  "test_interval", "display_testset", "plot_dpi", "plot_max_points"])].sort();
KEY_CATALOGS.simulgenvae = [...new Set([...KEY_CATALOGS.simulgenvae,
  "test_interval", "display_testset", "num_test_samples", "plot_dpi"])].sort();
KEY_CATALOGS.sdfflow = [...new Set([...KEY_CATALOGS.sdfflow, "display_testset"])].sort();
export const SIMULGEN_REMOVED_NOOPS = new Set(["load_all", "plot_mode", "recon_iter"]);
KEY_CATALOGS.simulgenvae = [...new Set([...KEY_CATALOGS.simulgenvae, "fsdp_min_params"])]
  .sort();
KEY_CATALOGS.meshgraphnetsV = [...new Set([
  ...KEY_CATALOGS.meshgraphnetsV,
  ...keys(`gamma_es es_samples es_steps es_noise_source es_start_epoch`),
  // Conditional FM prior architecture (ai_cae4all/specs/meshgraphnets_variational.py
  // VAR_KEYS, persisted by training_profiles/setup.py::build_model_config).
  ...keys(`prior_velocity_hidden_dim prior_fm_moments prior_condition_hidden_dim prior_fm_velocity_arch prior_fm_blocks prior_fm_moment_hidden_dim prior_fm_moment_weight prior_fm_moment_min_scale prior_fm_moment_max_scale prior_moment_calibration_epochs training_seed`)
])].sort();
// SDFFlow v3 recipe + `evaluate` mode (ai_cae4all/specs/sdfflow.py SDFFLOW_KEYS):
// FPS encoder queries, relative posterior-std floor, parent-grouped split,
// best-val VAE checkpoint, decoder-frozen latent refinement, held-out
// evaluation controls, and the interpolation-space switch.
KEY_CATALOGS.sdfflow = [...new Set([
  ...KEY_CATALOGS.sdfflow,
  "opt_seed",
  ...keys(`encoder_query_type posterior_min_std_rel split_by_parent vae_best_modelpath fm_best_modelpath latent_refine_steps latent_refine_lr latent_refine_prior_weight eval_split eval_num_shapes eval_seed interpolation_space`),
  // Conditional generation (docs/research/sdfflow/CONDITIONAL_GENERATION_DESIGN_2026-09.md):
  // per-dimension condition dropout, sample-time descriptor guidance (C2) and
  // Newton correction (E2) with their shared calibration artifact, the FEA
  // condition audit, the fixed-noise condition sweep, and the evaluate tasks.
  ...keys(`cond_dropout_mode guidance_enabled guidance_t_start guidance_eta guidance_step_mode guidance_targets soft_descriptor_resolution soft_descriptor_tau descriptor_calibration_path newton_rounds newton_step_cap_rms newton_line_search_tries newton_measure_resolution condition_audit cond_values_a cond_values_b sweep_steps interpolation_steps eval_task eval_methods calibration_num_shapes calibration_samples_per_shape cond_dropout_all_prob calibration_min_r2 eval_exclude_shapes`)
])].sort();

// Latent placement and regularizer (ai_cae4all/specs/meshgraphnets_variational.py
// VAR_KEYS, validate_latent_placement): latent_type global | local | hybrid
// (local is what the retired HI-MGNflow route trained, hybrid is HI-MGN-hybrid),
// the local latent's width and posterior depth, and mmd | kl regularization;
// then the local/hybrid switches (validate_coarse_prior): which levels read
// z_l, the hybrid z_g MMD weight, and the coarse FM prior's net/target/draws.
KEY_CATALOGS.meshgraphnetsV = [...new Set([
  ...KEY_CATALOGS.meshgraphnetsV,
  ...keys(`latent_type latent_ch vae_local_mp_layers latent_reg kl_weight`),
  ...keys(`local_inject local_dropout local_warmup_epochs zg_anchor_weight posterior_max_std_g lambda_mmd_g prior_arch prior_param prior_tf_heads prior_tf_dropout prior_fm_draws prior_cond_noise prior_trunk prior_fm_time_power mmd_cond_width stochastic_mode noise_draws noise_loss`)
])].sort();

export const MODEL_CATALOG = {
  simulgenvae: {
    label: "SimulGen-VAE", short: "SGV", accent: "#a45b6e", modes: ["train", "train_vae", "train_lc", "reconstruct"],
    keys: KEY_CATALOGS.simulgenvae,
    description: "Hierarchical VAE plus a latent conditioner (CSV, condition image, or the dataset's own cond_var rows) for parametric transient or static simulation fields.",
    dataset: "fixed-geometry mesh HDF5",
    defaults: {
      model: "simulgenvae", mode: "train", gpu_ids: "0", parallel_mode: "single",
      // ex9, not ex1: SimulGen-VAE needs ONE fixed (T, N) for every sample and
      // ex1_static_thermoelastic.h5 holds 100 different shapes, so this default could never train
      // (STUDIO-SGV-FIXED-001). num_var 2 = ux,uy per
      // configs/SimulGenVAE/deterministic/ex9/baseline/config_train_lsh_vae.txt; cond_var 2 + lc_data_type
      // hdf5 reads the conditioner from ex9's own trailing input-only rows,
      // which is why no param_dir is set -- the ex1_conditions.csv this used to
      // point at does not exist on disk (STUDIO-SGV-PARAM-001).
      dataset_dir: "../../dataset/deterministic/ex9_plasticity.h5", split_seed: "42", output_dir: "../../output/simulgenvae/studio",
      vae_modelpath: "../../output/simulgenvae/studio/simulgenvae_vae.pth",
      lc_modelpath: "../../output/simulgenvae/studio/simulgenvae_lc.pth",
      num_var: "2", cond_var: "2", field_start_row: "3", node_start: "0", node_end: "0", timesteps_reduced: "0",
      latent_dim: "8", latent_dim_end: "32", num_filter_enc: "1024 512 256 128",
      network_size: "small", loss_type: "1", alpha: "1000000", init_beta_divisor: "4",
      vae_training_epochs: "2000", vae_batch_size: "16", vae_learningr: "0.001",
      lc_filter: "32 64 128 256 512 1024", lc_data_type: "hdf5",
      lc_dropout: "0.2", use_spatial_attention: "1",
      lc_training_epochs: "5000", lc_batch_size: "64", lc_learningr: "0.001",
      // train_vae / train_lc use the generic trio rather than the vae_*/lc_*
      // variants, so without these a block switched to either mode reported three
      // missing required keys. The stage presets still override them per stage.
      training_epochs: "2000", batch_size: "16", learningr: "0.001",
      skip_completed_stages: "True"
    }
  },
  mlp: {
    label: "Simple MLP", short: "MLP", accent: "#a66a45", modes: ["train", "inference"], keys: KEY_CATALOGS.mlp,
    description: "Tabular X[S,N] to Y[S,M] regression for global engineering responses.", dataset: "table HDF5",
    defaults: { model: "mlp", mode: "train", gpu_ids: "0", modelpath: "../../output/mlp/studio/mlp.pth", hidden_layers: "256,256,128", activation: "gelu", training_epochs: "200", batch_size: "32", learningr: "0.001" }
  },
  meshgraphnets: {
    label: "MeshGraphNets", short: "MGN", accent: "#19715e", modes: ["train", "inference"], keys: KEY_CATALOGS.meshgraphnets,
    description: "Deterministic graph-network simulator with Flat, HI-MGN, and BSMS-GNN presets.", dataset: "mesh HDF5",
    // edge_var is required and MGN-EDGE-001 rejects anything but 8, so leaving it
    // unset only ever produced a required-field error the user had to guess at.
    defaults: { model: "meshgraphnets", mode: "train", gpu_ids: "0", modelpath: "../../output/meshgraphnets/studio/meshgraphnets.pth", message_passing_num: "15", latent_dim: "128", edge_var: "8", use_multiscale: "False", training_epochs: "500", batch_size: "4", learningr: "0.0001" }
  },
  "meshgraphnets-v": {
    label: "MeshGraphNets-V", short: "MGN-V", accent: "#407d69", modes: ["train", "inference"], keys: KEY_CATALOGS.meshgraphnetsV,
    description: "Variational mesh simulator with conditional priors and stochastic trajectories.", dataset: "mesh HDF5",
    // message_passing_num is required on a flat run (MGN-MP-REQ), and use_vae
    // defaults to False natively -- without it a fresh "variational" block
    // trained a deterministic model and every vae_* value here was inert.
    defaults: { model: "meshgraphnets-v", mode: "train", gpu_ids: "0", modelpath: "../../output/meshgraphnets-v/studio/meshgraphnets_v.pth", message_passing_num: "15", latent_dim: "128", edge_var: "8", use_vae: "True", vae_latent_dim: "256", num_vae_samples: "32", training_epochs: "500", batch_size: "4", learningr: "0.0001" }
  },
  point_deeponet: {
    label: "Point-DeepONet", short: "P-DON", accent: "#3d718d", modes: ["train", "inference"], keys: KEY_CATALOGS.operator,
    description: "Point-conditioned operator for arbitrary-query field prediction.", dataset: "mesh HDF5",
    // point_feature_dim / pointnet_depth / point_trunk_depth were missing here --
    // NOVAR-REQ rejects a Point-DeepONet train block on all three, same class of
    // bug as sdfflow's missing dataset_dir. Values mirror
    // configs/Neural_Operator/deterministic/ex9/baseline/config_train_point_deeponet.txt,
    // the one benchmarked, working Point-DeepONet configuration in the repo.
    defaults: { model: "point_deeponet", mode: "train", gpu_ids: "0", modelpath: "../../output/point_deeponet/studio/point_deeponet.pth", coordinate_normalization: "centered_isotropic", point_variant: "mesh_state", point_sensor_count: "0", point_hidden_channels: "128", point_feature_dim: "128", pointnet_depth: "3", point_trunk_depth: "3", point_refiner_depth: "2", training_epochs: "500", batch_size: "8", learningr: "0.0001", weight_decay: "0.00001" }
  },
  deeponet: {
    label: "DeepONet", short: "DON", accent: "#526f9d", modes: ["train", "inference"], keys: KEY_CATALOGS.operator,
    description: "Branch/trunk neural operator on the shared mesh dataset contract.", dataset: "mesh HDF5",
    // deeponet_sensor_resolution / deeponet_basis_dim were missing -- both
    // NOVAR-REQ required. Values mirror
    // configs/Neural_Operator/deterministic/ex9/baseline/config_train_deeponet.txt.
    defaults: { model: "deeponet", mode: "train", gpu_ids: "0", modelpath: "../../output/deeponet/studio/deeponet.pth", coordinate_normalization: "centered_isotropic", deeponet_sensor_resolution: "32, 16", deeponet_hidden_channels: "256", deeponet_branch_depth: "4", deeponet_trunk_depth: "4", deeponet_basis_dim: "128", deeponet_activation: "relu", training_epochs: "500", batch_size: "8", learningr: "0.0001", weight_decay: "0.0001" }
  },
  fno: {
    label: "FNO", short: "FNO", accent: "#6561a3", modes: ["train", "inference"], keys: KEY_CATALOGS.operator,
    description: "Fourier Neural Operator with explicit grid and spectral-mode controls.", dataset: "mesh HDF5",
    // Grid and modes mirror configs/Neural_Operator/deterministic/ex9/baseline/config_train_fno.txt.
    // Their length must equal the dataset's spatial dimension (NOVAR-FNO-001
    // only checks that the two agree), so a 3-D dataset needs three entries.
    defaults: { model: "fno", mode: "train", gpu_ids: "0", modelpath: "../../output/fno/studio/fno.pth", coordinate_normalization: "centered_isotropic", fno_variant: "mesh", fno_grid_resolution: "128, 32", fno_modes: "12, 12", fno_hidden_channels: "32", fno_layers: "4", training_epochs: "500", batch_size: "8", learningr: "0.0001", weight_decay: "0.0001" }
  },
  transolver: {
    label: "Transolver3", short: "TR3", accent: "#9a5e55", modes: ["train", "inference"], keys: KEY_CATALOGS.transolver,
    description: "Physics-Attention with slice-space and node-sharded execution controls.", dataset: "mesh HDF5",
    // Mirrors configs/Transolver/deterministic/ex9/baseline/config_train_transolver3.txt.
    defaults: { model: "transolver", mode: "train", gpu_ids: "0", modelpath: "../../output/transolver/studio/transolver.pth", coordinate_normalization: "centered_isotropic", latent_dim: "256", num_layers: "8", num_heads: "8", slice_num: "64", mlp_ratio: "2", attention_kernel: "slice_space", chunk_size: "4096", use_checkpointing: "True", training_epochs: "500", batch_size: "1", learningr: "0.001", weight_decay: "0.05", warmup_epochs: "25", max_grad_norm: "1" }
  },
  ab_upt: {
    label: "AB-UPT", short: "ABUPT", accent: "#4f7d8c", modes: ["train", "inference"], keys: KEY_CATALOGS.ab_upt,
    description: "Anchored-branched universal physics transformer: anchor attention with 3D RoPE, optional supernode geometry encoder and surface/volume branches.", dataset: "mesh HDF5",
    // Mirrors configs/AB_UPT/deterministic/ex9/baseline/config_train_ab_upt.txt.
    defaults: { model: "ab_upt", mode: "train", gpu_ids: "0", modelpath: "../../output/ab_upt/studio/ab_upt.pth", coordinate_normalization: "centered_isotropic", latent_dim: "192", num_layers: "7", num_heads: "3", mlp_ratio: "4", anchor_nodes: "4096", query_nodes: "0", anchor_infer_nodes: "0", geometry_supernodes: "1024", geometry_neighbors: "16", geometry_radius: "0", geometry_blocks: "1", optimizer: "adamw", use_checkpointing: "True", training_epochs: "500", batch_size: "1", learningr: "0.001", weight_decay: "0.05", warmup_epochs: "25", max_grad_norm: "1" }
  },
  sdfflow: {
    label: "SDFFlow", short: "SDF", accent: "#8b7837", modes: ["train", "train_vae", "train_fm", "sample", "reconstruct", "interpolate", "optimize", "evaluate"], keys: KEY_CATALOGS.sdfflow,
    description: "SDF-VAE and conditional flow matching for CAD candidate generation.", dataset: "SDF HDF5",
    // SDFFlow's train route requires 25 keys. Without architecture/checkpoint
    // defaults a freshly added block needed 18 hand-typed values before it could
    // even reach preflight, so the architecture and training values below mirror
    // configs/SDFFlow/geometry_generation/ex1/baseline/config_train_sdfflow.txt
    // (the v3 recipe: FPS encoder queries, parent-grouped split, DiT FM trunk,
    // plus the token-count study's 128 tokens and flow-stage prescription).
    // Only the paths are the Studio's own.
    defaults: {
      model: "sdfflow", mode: "train", gpu_ids: "0", seed: "42",
      // deepjeb.h5 is the only staged SDF dataset.
      dataset_dir: "../../dataset/geometry_generation/ex1_deepjeb.h5", split_seed: "42",
      // DeepJEB shapes come in parent families; a shape-level split puts a
      // sibling of every held-out shape in train (an interpolation split).
      split_by_parent: "True",
      num_encoder_points: "6144", num_query_points: "8192",
      latent_tokens: "128", latent_dim: "32",
      encoder_query_type: "fps", encoder_dim: "256", encoder_heads: "8", encoder_blocks: "4",
      encoder_self_attention: "True",
      decoder_type: "attention", decoder_hidden: "256", decoder_layers: "4", decoder_heads: "8",
      fourier_bands: "8",
      // Mirrors ex1's train config: the KL sweep showed 1e-4 collapses the posterior;
      // 1e-8 is the value the token-count study trained with.
      kl_weight: "0.00000001", clamp_dist: "0.1", deterministic_warmup_epochs: "50",
      posterior_noise_warmup_epochs: "100", posterior_noise_max_scale: "1",
      kl_warmup_epochs: "200", posterior_min_std_rel: "0.05",
      surface_weight: "1", normal_weight: "0.1", eikonal_weight: "0.1", hybrid_grad_points: "1024",
      // use_conditions defaults to FALSE in the spec, so condition_names alone
      // would leave the FM stage unconditioned and the generative pipeline, which
      // steers generation with cond_values, with nothing to steer. Turning it on
      // makes cond_dropout mandatory (SDF-COND-001); dropout is what enables
      // classifier-free guidance at sample time.
      use_conditions: "True", condition_names: "volume, area",
      min_condition_std: "0.00001", condition_clip: "5",
      cond_dropout: "0.2", cond_dropout_mode: "all",
      // Flow-stage prescription: larger DiT, time sampling shifted for 128 tokens,
      // 8 posterior draws per training shape (hence 250 FM epochs, not 500).
      fm_arch: "dit", fm_hidden: "512", fm_blocks: "12", fm_heads: "8", fm_cond_hidden: "128",
      fm_time_sampling: "logit_normal", fm_time_logit_mean: "-0.693", fm_time_logit_std: "1",
      fm_latent_draws: "8", encode_batch_size: "8", ode_steps: "50",
      vae_training_epochs: "1500", vae_batch_size: "8", vae_learningr: "0.0001",
      vae_weight_decay: "0.0001", vae_warmup_epochs: "20", vae_num_workers: "2",
      vae_use_amp: "False", vae_use_ema: "True", vae_ema_decay: "0.99",
      vae_val_interval: "5", vae_test_interval: "100", vae_num_test_shapes: "2", vae_mc_resolution_test: "64",
      fm_training_epochs: "250", fm_batch_size: "64", fm_learningr: "0.0001",
      fm_weight_decay: "0.0001", fm_warmup_epochs: "10", fm_num_workers: "0",
      fm_use_amp: "True", fm_use_ema: "True", fm_ema_decay: "0.99",
      fm_val_interval: "5", fm_test_interval: "50", fm_num_test_shapes: "2", fm_mc_resolution_test: "64",
      display_testset: "True",
      // Reuse a finished, config-compatible VAE stage instead of retraining it
      // when only the FM stage changed.
      skip_completed_stages: "True",
      output_dir: "../../output/geometry_generation/studio",
      vae_modelpath: "../../output/geometry_generation/studio/sdfflow_vae.pth",
      fm_modelpath: "../../output/geometry_generation/studio/sdfflow_fm.pth",
      fm_best_modelpath: "../../output/geometry_generation/studio/sdfflow_fm_best.pth",
      // train_vae / train_fm read the generic trio instead of the vae_*/fm_* pair.
      training_epochs: "1500", batch_size: "8", learningr: "0.0001"
    }
  },
  sar: {
    label: "SAR", short: "SAR", accent: "#5d7a3c", modes: ["train", "train_vae", "train_sar", "inference"], keys: KEY_CATALOGS.sar,
    description: "Scale-autoregressive flow matching (Lino & Thuerey 2026): a graph VAE plus a coarse-to-fine latent flow model that samples a field distribution per geometry.",
    dataset: "mesh HDF5",
    // The architecture and optimiser values mirror
    // configs/SAR/probabilistic/ex3/config_train_sar.txt (the upstream
    // examples/Wing recipe, batch cut to 2 with gradient accumulation). The data
    // keys are ex1's, not ex3's: ex3_shell_buckling.h5 is not staged locally, and
    // ex1 is the staged one-to-many set -- 9 tcool values x 8 seeds, so a SAR
    // "system" is one tcool group (split_group_attr tcool) and its states are the
    // seeds' final fields. Rows: 3 coords + 4 state (density, pressure, vx, vy)
    // + 1 condition (tcool), no node-type row. With only 7 train systems,
    // draws_per_epoch 8 visits every training draw once per epoch.
    defaults: {
      model: "sar", mode: "train", gpu_ids: "0",
      dataset_dir: "../../dataset/probabilistic/ex1_turbulent_radiative_layer.h5",
      infer_dataset: "../../dataset/probabilistic/ex1_turbulent_radiative_layer_infer.h5",
      split_seed: "42", split_group_attr: "tcool",
      vae_modelpath: "../../output/sar/studio/vae.pth",
      modelpath: "../../output/sar/studio/model.pth",
      log_file_dir: "../../output/sar/studio/train.log",
      inference_output_dir: "../../output/sar/studio/infer",
      output_var: "4", cond_var: "1", use_node_types: "False",
      training_seed: "42", num_workers: "2", draws_per_epoch: "8", val_draws_per_geometry: "4",
      val_interval: "10", test_interval: "50", display_trainset: "True", display_testset: "True",
      viz_num_samples: "16", dense_attention: "True", use_checkpointing: "True", edge_attr_r: "auto",
      vae_num_layers: "2", vae_d_model: "128", vae_dropout: "0.1", vae_kl_weight: "1e-6", vae_noise_std: "0.01",
      vae_batch_size: "2", vae_grad_accum: "32", vae_learningr: "1e-4", vae_lr_factor: "0.1",
      vae_lr_patience: "250", vae_lr_threshold: "1e-6", vae_training_epochs: "3000",
      sar_num_iters: "3", sar_num_cond_layers: "8", sar_num_ar_layers: "8", sar_num_sampler_layers: "8",
      sar_d_model: "128", sar_num_slices: "64", sar_num_heads: "8", sar_dropout: "0.1", sar_noise_std: "0.01",
      sar_sampler_batch_size: "4", sar_batch_size: "2", sar_grad_accum: "16", sar_learningr: "1e-3",
      sar_lr_factor: "0.1", sar_lr_patience: "100", sar_lr_threshold: "1e-5", sar_training_epochs: "2000",
      sample_steps: "20, 11, 2", sample_batch_size: "8",
      // Mode inference writes one MGN-V-layout rollout file per (scene, sample);
      // those files are what Evaluate Predictions scores, so the template keeps
      // them (8 draws x 18 held-out scenes, ~1.6 MB each on ex1).
      save_rollouts: "True",
      // What the spread histogram of mode inference reduces each sample to;
      // mirrors the MGN-V ex1 inference config (density range).
      spread_channel: "0", spread_label: "density", spread_stat: "range"
    }
  },
  ldgn: {
    label: "LDGN", short: "LDGN", accent: "#6b5a8e", modes: ["train", "train_vae", "train_ldgn", "inference"], keys: KEY_CATALOGS.ldgn,
    description: "Latent diffusion graph net (Lino, Pfaff & Thuerey, ICLR 2025): a multi-scale graph VAE plus a DDPM denoiser in its latent space that samples a field distribution per geometry.",
    dataset: "mesh HDF5",
    // The architecture and optimiser values mirror
    // configs/LDGN/probabilistic/ex3/config_train_ldgn.txt (the upstream
    // dgn4cfd examples/Wing recipe, batch cut to 2 with gradient accumulation).
    // The data keys are ex1's, for the same reason as SAR's: ex3 is not staged
    // locally, ex1 is (one system = one tcool group, its 8 seeds the states;
    // 3 coords + 4 state + 1 condition, no node-type row).
    defaults: {
      model: "ldgn", mode: "train", gpu_ids: "0",
      dataset_dir: "../../dataset/probabilistic/ex1_turbulent_radiative_layer.h5",
      infer_dataset: "../../dataset/probabilistic/ex1_turbulent_radiative_layer_infer.h5",
      split_seed: "42", split_group_attr: "tcool",
      vae_modelpath: "../../output/ldgn/studio/vae.pth",
      modelpath: "../../output/ldgn/studio/model.pth",
      log_file_dir: "../../output/ldgn/studio/train.log",
      inference_output_dir: "../../output/ldgn/studio/infer",
      output_var: "4", cond_var: "1", use_node_types: "False",
      training_seed: "42", num_workers: "2", draws_per_epoch: "8", val_draws_per_geometry: "4",
      val_interval: "10", test_interval: "50", display_trainset: "True", display_testset: "True",
      viz_num_samples: "16", edge_attr_r: "auto", grad_clip: "1.0",
      vae_depths: "2, 2, 1", vae_fnns_depth: "2", vae_fnns_width: "126", vae_latent_features: "1",
      vae_aggr: "sum", vae_dropout: "0.1", vae_norm_latents: "True", vae_kl_reg: "1e-6",
      vae_batch_size: "2", vae_grad_accum: "16", vae_learningr: "1e-4", vae_lr_factor: "0.1",
      vae_lr_patience: "250", vae_lr_threshold: "1e-8", vae_training_epochs: "3000",
      ldgn_depths: "1, 2, 2, 2", ldgn_fnns_depth: "2", ldgn_fnns_width: "128", ldgn_aggr: "sum",
      ldgn_dropout: "0.1", ldgn_diffusion_steps: "1000", ldgn_schedule: "linear",
      ldgn_learnable_variance: "True", ldgn_lambda_vlb: "1e-3", ldgn_step_sampler: "importance",
      ldgn_batch_size: "2", ldgn_grad_accum: "16", ldgn_learningr: "1e-4", ldgn_lr_factor: "0.1",
      ldgn_lr_patience: "250", ldgn_lr_threshold: "1e-8", ldgn_training_epochs: "5000",
      // upstream Wing notebook: 50 linearly spaced of the 1000 trained steps
      sample_steps: "50", sample_step_schedule: "linear", sample_batch_size: "8",
      save_rollouts: "True",
      spread_channel: "0", spread_label: "density", spread_stat: "range"
    }
  }
};

/**
 * The checked-in train configs a model block's "High performance" and
 * "Low VRAM" presets read: the largest recipe the repo has run for the route,
 * and the smallest. Only the recipe is copied (config.js presetRecipe says
 * what stays the block's own), and Low VRAM additionally runs batch_size 1.
 *
 *  - meshgraphnets: both are the HI-MGN recipe. MGN checkpoints one GnBlock at
 *    a time, so under use_checkpointing activation memory follows the number
 *    of full-resolution blocks -- 15 on flat MGN, 4 + 4 on HI-MGN -- which makes
 *    HI-MGN the smaller of the two, not the larger. ex8 is ex9's recipe at batch 1.
 *  - meshgraphnets-v: the tuned SAOI run (mp_per_level 4,6,8,6,4,
 *    4 hierarchy variants, the larger prior) against the probabilistic ex1
 *    baseline (2,3,5,3,2).
 *  - transolver: ex3_full, 24 layers in full precision, against ex9, 8 under AMP.
 *  - fno / deeponet: ex9 against ex10 (batch 1; FNO width 20 instead of 32).
 *  - point_deeponet: ex9 reads every node (point_sensor_count 0); ex1 5000 at batch 1.
 *  - sdfflow: ex3's 512 latent tokens against ex2's 128.
 *  - simulgenvae: ex9 against ex3_full, the same network at vae_batch_size 2.
 * MLP has no checked-in config, so its menu keeps "Studio defaults".
 */
export const PRESET_SOURCES = {
  meshgraphnets: {
    high: { path: "configs/MeshGraphNets/deterministic/ex9/baseline/config_train_himgn.txt", note: "ex9 HI-MGN" },
    low: { path: "configs/MeshGraphNets/deterministic/ex8/baseline/config_train_himgn.txt", note: "ex8 HI-MGN" }
  },
  "meshgraphnets-v": {
    high: { path: "configs/MeshGraphNets_Variational/SAOI_run/config_train_bot.txt", note: "SAOI run" },
    low: { path: "configs/MeshGraphNets_Variational/probabilistic/ex1/baseline/config_train_himgn_v.txt", note: "probabilistic ex1" }
  },
  transolver: {
    high: { path: "configs/Transolver/deterministic/ex3_full/baseline/config_train_transolver3.txt", note: "ex3_full, 24 layers" },
    low: { path: "configs/Transolver/deterministic/ex9/baseline/config_train_transolver3.txt", note: "ex9, 8 layers" }
  },
  ab_upt: {
    high: { path: "configs/AB_UPT/deterministic/ex3_full/baseline/config_train_ab_upt.txt", note: "ex3_full, 23 layers" },
    low: { path: "configs/AB_UPT/deterministic/ex9/baseline/config_train_ab_upt.txt", note: "ex9, 7 layers" }
  },
  fno: {
    high: { path: "configs/Neural_Operator/deterministic/ex9/baseline/config_train_fno.txt", note: "ex9" },
    low: { path: "configs/Neural_Operator/deterministic/ex10/baseline/config_train_fno.txt", note: "ex10" }
  },
  deeponet: {
    high: { path: "configs/Neural_Operator/deterministic/ex9/baseline/config_train_deeponet.txt", note: "ex9" },
    low: { path: "configs/Neural_Operator/deterministic/ex10/baseline/config_train_deeponet.txt", note: "ex10" }
  },
  point_deeponet: {
    high: { path: "configs/Neural_Operator/deterministic/ex9/baseline/config_train_point_deeponet.txt", note: "ex9, all nodes" },
    low: { path: "configs/Neural_Operator/deterministic/ex1/baseline/config_train_point_deeponet.txt", note: "ex1, 5000 sensors" }
  },
  sdfflow: {
    high: { path: "configs/SDFFlow/geometry_generation/ex3/tokens512/config_train_sdfflow.txt", note: "ex3 T512 arm, 512 tokens" },
    low: { path: "configs/SDFFlow/geometry_generation/ex2/baseline/config_train_sdfflow.txt", note: "ex2, 128 tokens" }
  },
  simulgenvae: {
    high: { path: "configs/SimulGenVAE/deterministic/ex9/baseline/config_train_lsh_vae.txt", note: "ex9" },
    low: { path: "configs/SimulGenVAE/deterministic/ex3_full/baseline/config_train_lsh_vae.txt", note: "ex3_full" }
  }
};

// Offline fallback only: with the backend up, registerLiveModel replaces each
// route's table with the spec's published `required`. This is a verbatim copy of
// spec.required_fields(model, mode) for every route (regenerate it from
// ai_cae4all, do not hand-edit); conditional requirements such as NOVAR-REQ or
// MGN-MULTI-REQ stay with preflight, exactly as they do when the backend is up.
export const REQUIRED = {
  deeponet: {
    train: keys(`batch_size coordinate_normalization dataset_dir gpu_ids input_var learningr mode model modelpath output_var training_epochs`),
    inference: keys(`gpu_ids infer_dataset input_var mode model modelpath output_var`)
  },
  fno: {
    train: keys(`batch_size coordinate_normalization dataset_dir gpu_ids input_var learningr mode model modelpath output_var training_epochs`),
    inference: keys(`gpu_ids infer_dataset input_var mode model modelpath output_var`)
  },
  meshgraphnets: {
    train: keys(`batch_size dataset_dir edge_var gpu_ids input_var latent_dim learningr mode model modelpath output_var training_epochs`),
    inference: keys(`edge_var gpu_ids infer_dataset input_var mode model modelpath output_var`)
  },
  "meshgraphnets-v": {
    train: keys(`batch_size dataset_dir edge_var gpu_ids input_var latent_dim learningr mode model modelpath output_var training_epochs`),
    inference: keys(`edge_var gpu_ids infer_dataset input_var mode model modelpath output_var`)
  },
  mlp: {
    train: keys(`batch_size dataset_dir gpu_ids input_var learningr mode model modelpath output_var training_epochs`),
    inference: keys(`gpu_ids infer_dataset input_var mode model modelpath output_var`)
  },
  point_deeponet: {
    train: keys(`batch_size coordinate_normalization dataset_dir gpu_ids input_var learningr mode model modelpath output_var training_epochs`),
    inference: keys(`gpu_ids infer_dataset input_var mode model modelpath output_var`)
  },
  sdfflow: {
    train: keys(`dataset_dir decoder_hidden decoder_layers decoder_type encoder_blocks encoder_dim encoder_heads fm_batch_size fm_blocks fm_cond_hidden fm_hidden fm_learningr fm_modelpath fm_training_epochs gpu_ids latent_dim latent_tokens mode model num_encoder_points num_query_points output_dir vae_batch_size vae_learningr vae_modelpath vae_training_epochs`),
    train_vae: keys(`batch_size dataset_dir decoder_hidden decoder_layers decoder_type encoder_blocks encoder_dim encoder_heads gpu_ids latent_dim latent_tokens learningr mode model num_encoder_points num_query_points output_dir training_epochs vae_modelpath`),
    train_fm: keys(`batch_size dataset_dir fm_blocks fm_cond_hidden fm_hidden fm_modelpath gpu_ids learningr mode model output_dir training_epochs vae_modelpath`),
    sample: keys(`fm_modelpath gpu_ids mc_resolution mode model num_samples ode_steps output_dir seed vae_modelpath`),
    reconstruct: keys(`gpu_ids input_mesh mc_resolution mode model output_dir vae_modelpath`),
    interpolate: keys(`fm_modelpath gpu_ids mc_resolution mode model ode_steps output_dir sample_index_a seed source_num_samples vae_modelpath`),
    optimize: keys(`fm_modelpath gpu_ids mc_resolution mode model ode_steps opt_baseline_size opt_budget opt_load_cases opt_popsize opt_subspace_dim output_dir seed vae_modelpath`),
    evaluate: keys(`dataset_dir gpu_ids mode model output_dir vae_modelpath`)
  },
  simulgenvae: {
    train: keys(`dataset_dir gpu_ids latent_dim latent_dim_end lc_batch_size lc_data_type lc_filter lc_learningr lc_modelpath lc_training_epochs mode model num_filter_enc vae_batch_size vae_learningr vae_modelpath vae_training_epochs`),
    train_vae: keys(`batch_size dataset_dir gpu_ids latent_dim latent_dim_end learningr mode model num_filter_enc training_epochs vae_modelpath`),
    train_lc: keys(`batch_size dataset_dir gpu_ids latent_dim latent_dim_end lc_data_type lc_filter lc_modelpath learningr mode model num_filter_enc training_epochs vae_modelpath`),
    reconstruct: keys(`dataset_dir gpu_ids latent_dim latent_dim_end lc_data_type lc_filter lc_modelpath mode model num_filter_enc output_dir vae_modelpath`)
  },
  transolver: {
    train: keys(`batch_size coordinate_normalization dataset_dir gpu_ids input_var learningr mode model modelpath output_var training_epochs`),
    inference: keys(`gpu_ids infer_dataset input_var mode model modelpath output_var`)
  },
  ab_upt: {
    train: keys(`batch_size dataset_dir gpu_ids input_var latent_dim learningr mode model modelpath num_heads num_layers output_var training_epochs`),
    inference: keys(`gpu_ids infer_dataset input_var mode model modelpath output_var`)
  }
};

export const CHOICES = {
  activation: ["relu", "gelu", "silu", "tanh"],
  norm: ["none", "batch", "layer"],
  input_normalization: ["standard", "minmax", "none"],
  output_normalization: ["standard", "minmax", "none"],
  output_activation: ["none", "relu", "sigmoid", "tanh", "softplus"],
  loss: ["mse", "mae", "huber"],
  network_size: ["small", "large"],
  // 'hdf5' reads the conditioner vector from the dataset's own cond_var rows
  // instead of a separate param_dir file; omitting it hid that path entirely.
  lc_data_type: ["csv", "image", "hdf5"],
  loss_type: ["1", "2", "3", "4"],
  attention_kernel: ["naive", "slice_space"],
  infer_mode: ["direct", "decoupled"],
  coordinate_normalization: ["centered_isotropic"],
  time_integration: ["ar_ot", "ar_rt"],
  // The bare 'voronoi' alias was removed and the native hierarchy build raises on
  // it (MGN-COARSEN-001); voronoi_seedmean is what every checked-in config uses.
  coarsening_type: ["bfs", "voronoi_centroid", "voronoi_inherit", "voronoi_seedmean"],
  condition_ood_policy: ["warn", "clamp", "error"],
  // fea is the exact mesh-and-solve path; surrogate swaps in a trained HI-MGN
  // forward pass -- see the Optimization block's own notes on when that
  // checkpoint's numbers can be trusted before switching a live run to it.
  opt_analysis: ["fea", "surrogate"],
  // SDF-OPT-NOISE-001; full requires opt_budget 0 (SDF-OPT-NOISE-002).
  opt_noise_mode: ["chart", "full"],
  decoder_type: ["mlp", "attention"],
  // SDFFlow v3 / evaluate-mode enums. Each is enforced by a spec validator
  // (SDF-EVAL-001, SDF-QUERY-001, and the interpolation_space check), so
  // without them the sheet took free text the launcher then rejected.
  eval_split: ["train", "val", "test"],
  encoder_query_type: ["learned", "fps"],
  interpolation_space: ["slerp_noise", "lerp_latent", "cond_sweep"],
  // SDFFlow conditional generation enums, each mirrored by a spec validator:
  // SDF-CDROP-001, SDF-GUIDE-001, SDF-AUDIT-001, SDF-EVAL-002. eval_methods is
  // a comma list (subset of plain,rejection,c2,e2,c2e2; SDF-EVAL-003), not an enum.
  cond_dropout_mode: ["all", "per_dim"],
  guidance_step_mode: ["velocity_dt", "per_step_jump"],
  condition_audit: ["geometric", "fea", "surrogate"],
  eval_task: ["reconstruction", "descriptor_calibration", "conditional"],
  fm_arch: ["mlp", "dit"],
  fm_time_sampling: ["uniform", "logit_normal"],
  point_variant: ["mesh_state"],
  point_sampling: ["random"],
  pointnet_activation: ["relu"],
  pointnet_norm: ["batch"],
  point_branch_merge: ["sum"],
  point_output_activation: ["identity", "tanh"],
  deeponet_branch_source: ["fixed_sensors"],
  deeponet_multi_output: ["split_both"],
  deeponet_activation: ["relu", "silu", "gelu", "tanh"],
  fno_variant: ["mesh", "paper_darcy"],
  fno_norm: ["none"],
  out_of_bounds_policy: ["error", "clamp"],
  sdf_source: ["none", "dataset", "sidecar", "mesh"],
  // MGNV-LATENT-TYPE.
  latent_type: ["global", "local", "hybrid"],
  best_by: ["recon", "crps"],
  // MeshGraphNets-V enums, each a spec validator: MGNV-PRIOR-FAMILY, the
  // prior_fm_solver check, MGNV-FM-ARCH, the z_conditioning check, and spread_stat.
  prior_family: ["fm", "gmm"],
  prior_fm_solver: ["heun", "euler"],
  inference_sampler: ["prior", "normal"],
  prior_fm_velocity_arch: ["mlp", "residual_film"],
  z_conditioning: ["concat", "adaln"],
  // MGNV-LATENT-TYPE / MGNV-LATENT-REG.
  latent_reg: ["mmd", "kl"],
  // MGNV-LATENT-CHOICE (LOCAL_INJECT_MODES / PRIOR_ARCHS / PRIOR_PARAMS / PRIOR_TRUNKS).
  local_inject: ["all", "coarsest"],
  prior_arch: ["gnn", "transformer"],
  prior_param: ["velocity", "x"],
  prior_trunk: ["fine", "multiscale", "decoder"],
  // STOCHASTIC_MODES in ai_cae4all/specs/meshgraphnets_variational.py.
  stochastic_mode: ["vae", "noise"],
  noise_loss: ["crps", "energy"],
  spread_stat: ["range", "mean", "std", "mag_max"],
  // SAR-SCOPE-001 (ai_cae4all/specs/sar.py SAMPLE_SCOPES) and LDGN-SCOPE-001.
  sample_scope: ["geometry", "scene"],
  // ai_cae4all/specs/ldgn.py: LDGN-AGGR-001, LDGN-SCHEDULE-001, LDGN-SAMPLER-001/002.
  vae_aggr: ["sum", "mean"],
  ldgn_aggr: ["sum", "mean"],
  ldgn_schedule: ["linear", "cosine"],
  ldgn_step_sampler: ["importance", "uniform"],
  sample_step_schedule: ["linear", "exp"],
  // SAR-SCALING-001 / LDGN-SCALING-001 (TARGET_SCALINGS); minmax is the default.
  target_scaling: ["minmax", "standard"]
};

// Per-route narrowing of a shared key's choices ({ "<model>": { key: [...] } }).
export const MODEL_CHOICES = Object.freeze({
  // ai_cae4all/specs/ab_upt.py: COORD_NORMALIZATIONS (ABUPT-COORD-001), OPTIMIZERS (ABUPT-OPTIM-001) and
  // the neighbour rule (ABUPT-GEOM-002).
  ab_upt: {
    coordinate_normalization: ["centered_isotropic", "bbox"], optimizer: ["adamw", "lion"],
    geometry_neighbor_selection: ["nearest", "index"]
  }
});

export const PARALLEL_MODE_CHOICES = Object.freeze({
  simulgenvae: ["single", "ddp", "fsdp"],
  sdfflow: ["single", "ddp", "fsdp"],
  transolver: ["ddp", "node_shard"],
  fno: ["ddp", "model_split"],
  meshgraphnets: ["ddp", "model_split"],
  "meshgraphnets-v": ["ddp", "model_split"]
});

export const BOOLEAN_KEYS = new Set(keys(`use_deformed_edge augment_geometry bipartite_unpool coarse_world_edges dense_attention display_testset display_trainset encoder_self_attention fit_latent_gmm fm_use_amp fm_use_ema guidance_enabled load_all make_histogram opt_fea_verify overfit_all_shapes point_resample_each_epoch resume_prior resume_training save_rollouts show_histogram skip_completed_stages small_output_init split_by_parent train_conditional_prior use_amp use_checkpointing use_compile use_conditional_prior use_ema use_multiscale use_node_types use_parallel_stats use_vae use_world_edges vae_graph_aware vae_norm_latents ldgn_learnable_variance vae_use_amp vae_use_ema lc_use_amp lc_use_ema write_preprocessing write_test_predictions`));
// AB-UPT switches (ai_cae4all/specs/ab_upt.py ABUPT-BOOL).
["decoder_norm", "small_output_init"].forEach(key => BOOLEAN_KEYS.add(key));
BOOLEAN_KEYS.delete("load_all");
export const OPERATOR_REMOVED = new Set(keys(`message_passing_num latent_dim edge_var world_radius_multiplier world_max_num_neighbors world_edge_backend coarse_world_edges multiscale_levels mp_per_level coarsening_type voronoi_clusters coarse_cache_per_worker use_vae vae_latent_dim vae_mp_layers vae_encoder_mp_layers vae_graph_aware free_bits posterior_min_std lambda_mmd lambda_kl lambda_det`));
// ai_cae4all/specs/ab_upt.py lists Transolver / MeshGraphNets keys only to reject them (ABUPT-FOREIGN-KEY).
export const AB_UPT_REJECTED = new Set(keys(`amortized_cache_nodes amortized_query_nodes amortized_training attention_kernel chunk_size coarse_world_edges coarsening_type dropout edge_var infer_mode message_passing_num mp_per_level multiscale_levels parallel_mode slice_num temperature_init temperature_max temperature_min use_multiscale use_world_edges voronoi_clusters world_edge_backend world_max_num_neighbors world_radius_multiplier`));
export const TRANSOLVER_REJECTED = new Set(keys(`edge_var message_passing_num mp_per_level coarsening_type voronoi_clusters multiscale_levels world_radius_multiplier world_max_num_neighbors world_edge_backend coarse_world_edges`));
// Exact mirrors of ai_cae4all/specs/meshgraphnets.py. The deterministic runtime
// RAISES on the first set (removed_feature_guard) and silently ignores the
// second, but the spec still lists both in known_keys so preflight can explain
// them -- which meant the config sheet showed all 56 as ordinary editable
// fields with generic help, and only a preflight round-trip revealed that
// setting one is an error.
export const MGN_NATIVE_REMOVED = new Set(keys(`alpha_recon beta_aux fit_latent_gmm free_bits gmm_components gmm_covariance_type gmm_reg_covar lambda_det lambda_kl lambda_mmd num_vae_samples inference_samples num_z posterior_min_std prior_batch_size prior_diagnose_interval prior_epochs prior_hidden_dim prior_learningr prior_loss_type prior_mc_samples prior_min_std prior_mixture_components prior_mp_layers prior_num_workers prior_temperature prior_val_interval resume_prior train_conditional_prior use_conditional_prior use_vae vae_graph_aware vae_latent_dim vae_mp_layers vae_encoder_mp_layers vae_valid_prior_samples`));
export const MGN_VARIATIONAL_IGNORED = new Set(keys(`eval_dataset histogram_bins histogram_clip_quantile make_histogram mmd_bandwidth prior_cov_rank prior_family prior_fm_steps prior_kl_reg_weight prior_nll_weight prior_type recon_loss show_histogram static_cache_per_worker inference_batch_size inference_batch_size_max inference_batch_size_min inference_batch_vram_fraction`));

export const VARIATIONAL_REMOVED = new Set(keys(`alpha_prior_max bipartite_unpool fit_latent_gmm free_bits gmm_components gmm_covariance_type gmm_reg_covar lambda_det lambda_kl positional_encoding residual_scale gamma_es es_samples es_steps es_noise_source es_start_epoch`));

// SDFFlow's `opt_*` keys are post-training settings: no training mode reads
// them, only the runs a CAD Generator launches. They are set on the CAD
// Generator, not on the SDFFlow model block, whose Full config files a leftover
// one under "Inactive / rejected" (config.js keyDisposition).
//
// The ones only `mode optimize` reads (inference_profiles/optimize.py) ...
export const SDFFLOW_OPTIMIZE_KEYS = [
  "opt_analysis", "opt_budget", "opt_baseline_size", "opt_popsize", "opt_screen_batch",
  "opt_load_cases", "opt_vertical_disp_max", "opt_stress_margin", "opt_disp_margin",
  "opt_stress_weight", "opt_disp_weight", "opt_fea_verify",
  "opt_subspace_dim", "opt_subspace_seed", "opt_condition_dims", "opt_latent_range",
  "opt_shell_scale", "opt_sigma0", "opt_seed",
  "opt_noise_mode", "opt_decode_stride", "opt_decode_band",
  "opt_verify_resolution", "opt_verify_target_faces", "opt_verify_mesh_size_max"
];
// ... and the structural ones sample (and evaluate, through it) also read for
// condition_audit fea | surrogate (inference_profiles/sample.py): material,
// frame, meshing, and the surrogate's files.
export const SDFFLOW_STRUCTURAL_KEYS = [
  "opt_length_scale", "opt_material_e", "opt_material_nu", "opt_material_rho",
  "opt_yield_stress", "opt_stress_percentile", "opt_mesh_size_max", "opt_target_faces",
  "opt_surrogate_target_nodes", "opt_surrogate_python",
  "opt_surrogate_config", "opt_surrogate_checkpoint"
];

export const BLOCK_SPECS = {
  "source.cad": {
    label: "CAD", category: "Sources", icon: "cad", accent: "#4c7f71", visual: "geometry", maturity: "native",
    description: "Select STEP, IGES, STL, PLY, or OBJ geometry and inspect every body.",
    inputs: [], outputs: [{ id: "geometry", type: "geometry", label: "geometry" }],
    // `units` is a statement, not a control: nothing in Studio or GeometryIngest
    // reads it and the ingest performs no unit conversion. It used to be an
    // editable "mm", which implied both. Rendered read-only by inspector.js.
    defaults: { path: "", units: "as stored in the file (no unit conversion)" }, sampleLabel: "CAD / mesh geometry"
  },
  "source.hdf5": {
    label: "HDF5 Dataset", category: "Sources", icon: "data", accent: "#3c7193", visual: "dataset", maturity: "native",
    description: "Browse samples, fields, geometry, splits, statistics, and verified parameter bindings.",
    inputs: [{ id: "parameters", type: "parameters", label: "parameter overlay", required: false }],
    outputs: [{ id: "data", type: "dataset", label: "configured dataset" }],
    // ex9 is what every shipped template trains on and the only staged dataset
    // every route (SimulGen-VAE included) accepts; a bare dataset block used to
    // default to ex1_static_thermoelastic.h5, which SimulGen-VAE rejects outright.
    defaults: { path: "dataset/deterministic/ex9_plasticity.h5", split: "seeded 80/10/10", edit_mode: "immutable overlay" }, sampleLabel: "900 samples"
  },
  "source.parameters": {
    label: "Design Parameters", category: "Sources", icon: "parameters", accent: "#b0713f", visual: "parameters", maturity: "adapter",
    description: "Bind named scalar, vector, profile, CSV, or image conditions to compatible dataset inputs.",
    inputs: [], outputs: [{ id: "parameters", type: "parameters", label: "parameter overlay" }],
    defaults: { binding: "CSV condition columns", value: "0.50", range_policy: "warn outside training range" }, sampleLabel: "HDF5 input / output map"
  },
  "source.checkpoint": {
    label: "Saved ML Model", category: "Sources", icon: "model", accent: "#795991", visual: "checkpoint", maturity: "native",
    description: "Load a .pth checkpoint or compatible multi-stage model bundle with lineage.",
    inputs: [], outputs: [{ id: "model", type: "checkpoint", label: "saved model" }],
    defaults: { path: "", version: "best", compatibility: "auto-detect" }, sampleLabel: "Select checkpoint", workspace: "deploy"
  },
  "prep.geometry": {
    label: "Geometry → HDF5 Dataset", category: "Preparation", icon: "prepare", accent: "#29745f", visual: "dataset", maturity: "native",
    description: "Convert CAD or surface geometry to the shared graph or point-cloud HDF5 contract.",
    inputs: [{ id: "geometry", type: "geometry", label: "geometry", required: true }],
    outputs: [{ id: "data", type: "dataset", label: "dataset" }],
    defaults: {
      mode: "inspect", reader: "auto", mesh_type: "surface", emit: "graph",
      num_fields: "3", num_points: "4096", resample_method: "fps", seed: "42",
      // gmsh target element size; 0 keeps gmsh's own default. These are the only
      // controls over mesh density when meshing CAD, so they must be reachable.
      mesh_size_min: "0", mesh_size_max: "0",
      output_dataset: "../../studio/runtime/geometry-ingest/geometry.h5", limit: "0"
    },
    sampleLabel: "Geometry ingest results", executable: true
  },
  "run.inference": {
    label: "Inference Run", category: "Execution", icon: "run", accent: "#b76b2a", visual: "field", maturity: "native",
    description: "Run a sample, batch, rollout, variational, SAR or LDGN ensemble, or SimulGen-VAE reconstruction.",
    inputs: [
      { id: "data", type: "dataset", label: "dataset", required: true },
      { id: "model", type: "checkpoint", label: "saved model", required: true },
      { id: "parameters", type: "parameters", label: "parameters", required: false }
    ],
    outputs: [{ id: "prediction", type: "field", label: "predictions" }, { id: "metrics", type: "metrics", label: "run statistics" }],
    defaults: {
      // `mode` and `viewer` are facts, not controls (nothing reads either; the
      // step's mode comes from the connected model block and the viewer is
      // fixed). Both used to be editable prose. inspector.js renders them
      // read-only per block type, because `mode` IS a real control elsewhere.
      mode: "resolved from the connected model block",
      // Which method to launch when no trainer is on the canvas. Read back from
      // the checkpoint itself when it can be identified; editable because a
      // checkpoint that records nothing about its family would otherwise leave
      // the block permanently unrunnable.
      model_id: "",
      gpu_ids: "0", infer_timesteps: "", inference_output_dir: "",
      batch_size: "16", num_workers: "", infer_chunk_size: "", infer_query_chunk_size: "",
      inference_samples: "", inference_batch_size: "",
      // SAR / LDGN: samples drawn per held-out geometry (blank = the route default, 64).
      num_samples: "",
      viewer: "prediction · truth · error · timestep player · distributions"
    }, sampleLabel: "20 reconstructions", executable: true
  },
  "run.cad_generator": {
    label: "CAD Generator", category: "Execution", icon: "run", accent: "#817336", visual: "candidates", maturity: "native",
    description: "Conditionally generate, reconstruct, or blend CAD candidates with SDFFlow.",
    inputs: [
      { id: "parameters", type: "parameters", label: "design parameters" },
      { id: "model", type: "checkpoint", label: "SDFFlow model", required: true },
      // Read only in `mode optimize` with opt_analysis surrogate. Wiring it
      // switches the block there (graph.js); the wired HI-MGN checkpoint
      // becomes opt_surrogate_checkpoint (autofill.js), and a wired HI-MGN
      // model block also supplies opt_surrogate_config, written from its own
      // config at Validate/Run (validate.js materializeStepConfigs). In any
      // other mode the wire is shown as unused in the inspector.
      { id: "surrogate", type: "checkpoint", label: "HI-MGN surrogate" }
    ],
    outputs: [{ id: "candidates", type: "candidates", label: "CAD candidates" }],
    defaults: {
      mode: "sample", num_samples: "24", cfg_scale: "2.5", ode_steps: "50",
      mc_resolution: "128", seed: "42", cond_values: "",
      geometry_checks: "automatic: connected + watertight + bounds",
      // `mode optimize` (generate -> analyze -> search). The optimization
      // settings live here, on the block that runs them, not on the SDFFlow
      // model block (whose training never reads them). These mirror the
      // checked-in configs/SDFFlow/geometry_generation/ex1/baseline/
      // config_optimize_sdfflow.txt; every other opt_* key sits under the
      // inspector's "More optimization settings" at its native default, except
      // the four the launcher asks to be stated (CFG-REC-001,
      // SDF-OPT-FEA-REC-001), which carry that file's values there.
      // opt_budget 0 is a screen: no search, one screening.csv row per design,
      // which is what the Optimization block ranks.
      opt_analysis: "fea", opt_budget: "120", opt_baseline_size: "12", opt_popsize: "8",
      opt_load_cases: "vertical, diagonal", opt_vertical_disp_max: "0.2", opt_stress_margin: "1",
      opt_length_scale: "0.10556", opt_yield_stress: "903e6", opt_mesh_size_max: "0.05", opt_target_faces: "12000",
      // `mode interpolate` blends two drawn samples; these mirror the checked-in
      // configs/SDFFlow/geometry_generation/ex1/baseline/config_interpolate_sdfflow.txt.
      // source_num_samples and sample_index_a have no launcher default, so the
      // block has to carry them for interpolate to pass preflight at all.
      interpolation_space: "slerp_noise", source_num_samples: "16",
      sample_index_a: "0", sample_index_b: "1", alpha: "0.5", interpolation_steps: "",
      // `mode reconstruct` encodes and re-decodes one mesh file.
      input_mesh: ""
    }, sampleLabel: "24 CAD candidates", executable: true
  },
  "optimize.design": {
    label: "Optimization", category: "Optimization", icon: "optimize", accent: "#8a613b", visual: "pareto", maturity: "adapter",
    // One input, not three. The block ranks the rows of one candidate/evaluation
    // CSV: connectedOptimizationCsv() reads a csv path off the connected source
    // and nothing else is consulted, so the former "physics evaluators"
    // (checkpoint) and "search variables" (parameters) ports accepted links that
    // changed no result -- a wire that promises an effect it cannot have.
    description: "Rank the rows of one candidate/evaluation CSV: hard constraints, then the feasible Pareto front with crowding-distance top-k.",
    inputs: [
      { id: "candidates", type: "candidates", label: "candidate / evaluation CSV", required: true }
    ],
    outputs: [{ id: "selected", type: "candidates", label: "Pareto designs" }, { id: "metrics", type: "metrics", label: "objective table" }, { id: "report", type: "report", label: "optimization report" }],
    defaults: {
      mode: "evaluate CSV candidate batch", csv_path: "",
      objectives: "volume,bbox_z", directions: "min,max",
      // No default constraint. "watertight >= 1" is a column of the DeepJEB
      // candidate table and of nothing else, so with the constraint box now
      // validated against the selected CSV the block arrived DISABLED for every
      // other input. Constraints are optional; the datalist suggests the real
      // columns of whichever CSV is chosen.
      constraints: "", selection: "feasible Pareto + diverse top-k", top_k: "6"
    }, sampleLabel: "No report yet", workspace: "optimization"
  },
  "evaluate.predictions": {
    label: "Evaluate Predictions", category: "Evaluation", icon: "evaluate", accent: "#1f7c66", visual: "parity", maturity: "adapter",
    description: "Compute compatible scalar and field metrics, distributions, and synchronized error views.",
    inputs: [{ id: "prediction", type: "field", label: "predictions", required: true }, { id: "truth", type: "dataset", label: "ground truth", required: true }],
    outputs: [{ id: "metrics", type: "metrics", label: "metrics" }, { id: "report", type: "report", label: "evaluation report" }],
    defaults: {
      // The metric set and its aggregates are fixed in studio_backend/analysis.py
      // (relative_l2, mae, rmse, max_absolute_error, r2; mean/median/p95/min/max).
      // These two rows state that; they were editable text that read as if the
      // user could choose, and understated what is actually computed.
      metrics: "relative L2 · MAE · RMSE · max abs error · R²", aggregate: "mean · median · p95 · min · max", error_view: "absolute + relative",
      mapping_mode: "schema", field_pairs: "", mapping_confirmed: "False"
    }, sampleLabel: "100 sample metrics", workspace: "evaluation"
  },
  "evaluate.training_metrics": {
    label: "Train Metrics", category: "Evaluation", icon: "evaluate", accent: "#167864", visual: "training", maturity: "native",
    description: "Plot every metric discovered in a connected model run, with per-metric include and exclude controls.",
    inputs: [{ id: "metrics", type: "metrics", label: "training metrics", required: true }],
    outputs: [{ id: "metrics", type: "metrics", label: "selected metrics" }, { id: "report", type: "report", label: "metric plots" }],
    defaults: { job_id: "", excluded_metrics: "", smoothing: "0", y_scale: "linear" }, sampleLabel: "all discovered metrics",
    isMetricsViewer: true
  },
  "evaluate.compare": {
    label: "Compare Models", category: "Evaluation", icon: "evaluate", accent: "#5e6f90", visual: "ranking", maturity: "native",
    description: "Compare graph-connected training runs or user-selected evaluation CSVs while keeping their source lineage visible.",
    inputs: [{ id: "metrics", type: "metrics", label: "model runs", required: true, multiple: true }],
    outputs: [{ id: "report", type: "report", label: "comparison" }],
    defaults: { metric: "", direction: "min", qualification: "same held-out set" }, sampleLabel: "10 compared models", workspace: "comparison"
  },
  "output.export": {
    label: "Export Results", category: "Outputs", icon: "output", accent: "#596560", visual: "export", maturity: "adapter",
    description: "Export selected datasets, fields, CAD, metrics, reports, or model files with provenance.",
    inputs: [{ id: "input", type: "artifact", label: "artifact", required: true }],
    outputs: [{ id: "files", type: "artifact", label: "files" }],
    // Both rows used to be untrue AND editable: export_artifact() in
    // studio_backend/analysis.py copies a file or ZIPs a directory verbatim --
    // there is no VTK/STL/HTML conversion -- and always writes under
    // studio/runtime/exports/<label>-<token>, never to output/studio/run_001.
    // export_label IS editable and is the only field that changes the output --
    // it names the directory the copy/ZIP lands in. Leaving it out of defaults
    // meant the block's inspector showed two read-only statements and no control.
    defaults: { export_label: "ai-cae4all-artifact", format: "as-is copy (file) or ZIP (directory) · no conversion", path: "studio/runtime/exports/<label>-<token>" }, sampleLabel: "13 files", workspace: "export"
  },
  "deploy.api": {
    label: "API Deployment", category: "Deployment", icon: "output", accent: "#4d6874", visual: "export", maturity: "adapter",
    description: "Run the validated portable inference API or build the Windows inference executable.",
    inputs: [{ id: "model", type: "checkpoint", label: "saved model", required: true }, { id: "data", type: "dataset", label: "sample data", required: false }],
    outputs: [{ id: "endpoint", type: "endpoint", label: "endpoint" }],
    defaults: {
      checkpoint_path: "", input_path: "", output_name: "studio-inference",
      timesteps: "", num_samples: "", ode_steps: "", cond_values: ""
    }, sampleLabel: "No deployment job yet", workspace: "deploy"
  }
};

function installModelBlock(modelId, model) {
  BLOCK_SPECS[`model.${modelId}`] = {
    label: model.label,
    category: "Models",
    icon: "model",
    accent: model.accent,
    visual: modelId === "simulgenvae" ? "latent" : "training",
    maturity: "native",
    description: model.description,
    inputs: [
      { id: "data", type: "dataset", label: "training data", required: true },
      { id: "parameters", type: "parameters", label: "conditions", required: false },
      { id: "resume", type: "checkpoint", label: "resume from", required: false }
    ],
    outputs: [{ id: "model", type: "checkpoint", label: modelId === "simulgenvae" ? "VAE + LC bundle" : "saved model" }, { id: "metrics", type: "metrics", label: "training metrics" }],
    defaults: { ...model.defaults },
    sampleLabel: modelId === "simulgenvae" ? "VAE stage 2 / 2" : "epoch 342 / 500",
    modelId, executable: true,
    isModel: true
  };
}

Object.entries(MODEL_CATALOG).forEach(([modelId, model]) => installModelBlock(modelId, model));

/**
 * Hide the curated model blocks the backend does not register. SAR and LDGN
 * are optional routes (tracked since 2026-12-04): the registry registers each only
 * when its method directory exists, so a checkout without one leaves it out and
 * its blocks and templates must not be offered. The block spec stays installed, so a saved
 * pipeline that already holds one still renders.
 */
export function markUnregisteredModels(liveModelIds) {
  const live = new Set(liveModelIds);
  Object.keys(MODEL_CATALOG).forEach(modelId => {
    const spec = BLOCK_SPECS[`model.${modelId}`];
    if (spec) spec.unregistered = !live.has(modelId);
  });
}

export function templateUsesUnregisteredModel(template) {
  return (template.nodes || []).some(node => BLOCK_SPECS[node[1]]?.unregistered);
}

/**
 * Keep a newly registered trainable route usable even before constants.js is
 * updated. Curated entries retain their richer copy/defaults; the live
 * MethodSpec always owns keys, modes, required fields, and published defaults.
 */
export function registerLiveModel(model) {
  if (!model?.model || model.spec_id === "geometry_ingest") return false;
  const modelId = String(model.model);
  const stringifyDefault = value => typeof value === "boolean"
    ? (value ? "True" : "False")
    : String(value ?? "");
  const liveDefaults = Object.fromEntries(
    Object.entries(model.defaults || {}).map(([key, value]) => [key, stringifyDefault(value)])
  );
  const liveDefaultsByMode = Object.fromEntries(
    Object.entries(model.defaults_by_mode || {}).map(([mode, defaults]) => [
      mode,
      Object.fromEntries(Object.entries(defaults || {}).map(([key, value]) => [key, stringifyDefault(value)]))
    ])
  );
  const existing = MODEL_CATALOG[modelId];
  const local = existing || {
    label: model.method || modelId,
    short: modelId.slice(0, 7).toUpperCase(),
    accent: "#486f78",
    description: `Live ${model.method || modelId} route published by the backend registry.`,
    defaults: { model: modelId, mode: model.modes?.[0] || "train", gpu_ids: "0" }
  };
  Object.assign(local, {
    keys: [...(model.known_keys || [])],
    modes: [...(model.modes || [])],
    required: model.required || {},
    dataset: model.dataset_kind || local.dataset || "backend-defined dataset",
    backend: model,
    backendDefaults: liveDefaults,
    backendDefaultsByMode: liveDefaultsByMode,
    // Curated defaults win over the spec's published ones: they are chosen for
    // the dataset the block ships pointed at (SimulGen-VAE's num_var 2 = ex9's
    // ux,uy), while a spec default is route-generic and was silently replacing
    // them (num_var 1). The spec's contract -- keys, required, modes -- is still
    // taken from the live registry above.
    defaults: { ...liveDefaults, ...(local.defaults || {}) }
  });
  MODEL_CATALOG[modelId] = local;
  if (!BLOCK_SPECS[`model.${modelId}`]) installModelBlock(modelId, local);
  else BLOCK_SPECS[`model.${modelId}`].defaults = { ...local.defaults };
  return !existing;
}

/**
 * Every mesh surrogate is wired the same way, so the shipped per-model pipelines
 * are generated instead of copy-pasted: one dataset feeds a trainer, a metrics
 * viewer hangs off the trainer, and inference → evaluation → export closes the loop.
 *
 * They all point at ex9 (plasticity: 900 samples x 3131 nodes x 20 steps), the
 * smallest staged mesh dataset. Where a checked-in
 * `configs/<method>/deterministic/ex9/baseline/config_train_*.txt` exists, the
 * trainer values mirror it key for key, minus what the Studio owns (modelpath,
 * log/output paths, gpu_ids, parallel_mode). That includes `cond_var 2`, without
 * which 50% of the loss would sit on constant targets, and `write_preprocessing
 * False`: the MeshGraphNets family defaults it ON and writes train-derived
 * normalizers back into the shared dataset file (preflight: PATH-MUTATE-002).
 */
const EX9_MESH = {
  dataset_dir: "../../dataset/deterministic/ex9_plasticity.h5",
  infer_dataset: "../../dataset/deterministic/ex9_plasticity_infer.h5",
  input_var: "2", output_var: "2", cond_var: "2",
  feature_loss_weights: "1, 1", positional_features: "4",
  use_node_types: "False", infer_timesteps: "19", split_seed: "42",
  time_integration: "ar_ot", training_epochs: "500",
  num_workers: "2", prefetch_factor: "2", grad_accum_steps: "1", augment_geometry: "False",
  use_checkpointing: "True", use_ema: "True", ema_decay: "0.99", use_parallel_stats: "False",
  val_interval: "5", test_interval: "50", test_batch_idx: "0, 1", plot_feature_idx: "0",
  display_trainset: "True", display_testset: "True",
  write_preprocessing: "False", use_world_edges: "False"
};

// Shared by the two ex9 MeshGraphNets configs (himgn, meshgraphnets).
const EX9_MGN = {
  batch_size: "8", learningr: "0.0001", weight_decay: "0.0", warmup_epochs: "5",
  std_noise: "0.01", use_amp: "True", edge_var: "8", latent_dim: "128",
  use_deformed_edge: "True", displacement_indices: "0, 1, -1"
};

// Shared by the three ex9 operator configs (deeponet, fno, point_deeponet).
const EX9_OPERATOR = {
  batch_size: "8", learningr: "0.0001", weight_decay: "0.0001", warmup_epochs: "5",
  std_noise: "0.01", use_amp: "False", use_multiscale: "False",
  coordinate_normalization: "centered_isotropic", operator_dim: "2",
  dimension_tolerance: "0.0001", grid_padding: "0.1", out_of_bounds_policy: "error",
  sdf_source: "none", global_condition_features: "none", integration_weight_source: "none",
  write_test_predictions: "True", max_grad_norm: "1", checkpoint_interval: "50"
};

function meshPipeline(name, modelType, trainerConfig = {}, inferenceConfig = {}) {
  // A trainerConfig key set to undefined drops a shared EX9_MESH key the route rejects.
  const trainer = Object.fromEntries(
    Object.entries({ ...EX9_MESH, ...trainerConfig }).filter(([, value]) => value !== undefined));
  return {
    name,
    nodes: [
      ["dataset", "source.hdf5", 35, 70, { path: "dataset/deterministic/ex9_plasticity.h5" }],
      // The inference dataset is its own source block on purpose. Wiring the
      // training dataset into the Inference block made the graph *say* "predict
      // the data you trained on", and because the graph wins over the trainer's
      // own infer_dataset, that is exactly what it did -- silently replacing
      // ex9_plasticity_infer.h5 with ex9_plasticity.h5 on every run. Two blocks keep the held-out
      // split visible on the canvas, which is where the user can see it.
      ["infer_dataset_src", "source.hdf5", 35, 300, { path: "dataset/deterministic/ex9_plasticity_infer.h5" }],
      ["trainer", modelType, 330, 70, trainer],
      ["train_metrics", "evaluate.training_metrics", 625, 390],
      // inferenceConfig: run-time readout choices that belong to the Inference
      // block, not the trainer.
      ["inference", "run.inference", 625, 70, { ...inferenceConfig }],
      ["evaluation", "evaluate.predictions", 920, 70],
      ["export", "output.export", 1215, 70]
    ],
    edges: [
      ["dataset", "data", "trainer", "data"],
      ["trainer", "metrics", "train_metrics", "metrics"],
      ["infer_dataset_src", "data", "inference", "data"],
      ["trainer", "model", "inference", "model"],
      ["inference", "prediction", "evaluation", "prediction"],
      ["infer_dataset_src", "data", "evaluation", "truth"],
      ["evaluation", "report", "export", "input"]
    ]
  };
}

export const TEMPLATES = {
  // Default pipeline. Mirrors configs/MeshGraphNets/deterministic/ex9/baseline/config_train_himgn.txt:
  // a 2-level Voronoi hierarchy (voronoi_seedmean — the bare "voronoi" alias was
  // removed and the native hierarchy build raises on it). message_passing_num
  // is the config's value too, but with use_multiscale on it is inert --
  // mp_per_level sets the depth, and the config sheet marks it inactive.
  himgn: meshPipeline("HI-MGN multiscale (ex9 plasticity)", "model.meshgraphnets", {
    ...EX9_MGN, message_passing_num: "28",
    use_multiscale: "True", coarsening_type: "voronoi_seedmean", multiscale_levels: "2",
    voronoi_clusters: "512, 64", mp_per_level: "4, 6, 8, 6, 4",
    pool_type: "mean", unpool_type: "sum", learned_interpolation: "True",
    voronoi_branches: "1, 1", coarse_world_edges: "False"
  }),
  /**
   * SimulGen-VAE, on ex9 rather than ex1, reading its conditions out of the
   * dataset instead of a CSV. Both changes fix a template that could not run:
   *
   *  - ex1_static_thermoelastic.h5 is NOT fixed geometry. SimulGen-VAE flattens the field rows into a
   *    dense [samples, channels, time] tensor, so every sample must share one
   *    (T, N); ex1 holds 100 *different* shapes and preflight rejected it with
   *    STUDIO-SGV-FIXED-001. The node even carried a "fixed N and T required"
   *    label while pointing at the one staged dataset that violates it. ex9 is
   *    (T=20, N=3131) for all 900 samples -- and is what every other template
   *    here already targets.
   *  - dataset/ex1_conditions.csv does not exist on disk (STUDIO-SGV-PARAM-001).
   *    `lc_data_type hdf5` + `cond_var 2` reads the conditioner's inputs from
   *    ex9's own trailing input-only rows (uz, die_profile), which removes the
   *    external file entirely -- so the separate parameters block and its two
   *    edges are gone, matching how every mesh template in this file is wired.
   *
   * num_var 2 = ux,uy (rows 3:5), as in configs/SimulGenVAE/deterministic/ex9/
   * baseline/config_train_lsh_vae.txt; the trailing rows are conditions, not
   * field channels. That config reads its conditions from a derived CSV instead
   * (dataset/derived/config_matrix/), which is the same two rows exported;
   * `hdf5` keeps the template independent of that derived file.
   */
  simulgen: {
    name: "SimulGen-VAE reconstruction (ex9)",
    nodes: [
      ["dataset", "source.hdf5", 35, 70, { path: "dataset/deterministic/ex9_plasticity.h5", compatibility: "fixed N and T required" }],
      // Held out on purpose: reconstructing the training split is not evidence.
      ["infer_dataset_src", "source.hdf5", 35, 300, { path: "dataset/deterministic/ex9_plasticity_infer.h5" }],
      ["simulgen", "model.simulgenvae", 330, 70, {
        dataset_dir: "../../dataset/deterministic/ex9_plasticity.h5", num_var: "2", field_start_row: "3",
        cond_var: "2", lc_data_type: "hdf5", vae_training_epochs: "20"
      }],
      ["train_metrics", "evaluate.training_metrics", 625, 390],
      ["inference", "run.inference", 625, 70, { mode: "SimulGen-VAE reconstruct" }],
      ["evaluation", "evaluate.predictions", 920, 70],
      ["export", "output.export", 1215, 70]
    ],
    edges: [
      ["dataset", "data", "simulgen", "data"],
      ["simulgen", "metrics", "train_metrics", "metrics"],
      ["infer_dataset_src", "data", "inference", "data"],
      ["simulgen", "model", "inference", "model"],
      ["inference", "prediction", "evaluation", "prediction"],
      ["infer_dataset_src", "data", "evaluation", "truth"],
      ["evaluation", "report", "export", "input"]
    ]
  },
  geometry: {
    // `ingest`, not `inspect`. The template wires the ingest block's output into
    // an Export block, but `inspect` is a dry run -- pipeline.py returns after
    // printing "no file written", and geometryConfigText only emits
    // output_dataset for `ingest` -- so the shipped pipeline's second half
    // pointed at a file its first half could never produce. `inspect` is still
    // one dropdown away for a dry check.
    name: "Geometry to HDF5 (ingest)",
    nodes: [
      ["cad", "source.cad", 35, 125, { path: "" }],
      // reader "auto", not "trimesh": the CAD block accepts .step/.stp/.iges/.igs,
      // which trimesh cannot read at all. auto routes CAD to gmsh and meshes to
      // trimesh, so it is correct for every extension the picker offers.
      ["ingest", "prep.geometry", 365, 125, { mode: "ingest", reader: "auto", mesh_type: "surface", emit: "graph, pointcloud", num_points: "4096", limit: "3" }],
      // No `path` override: exports always land under studio/runtime/exports/.
      ["export", "output.export", 710, 125]
    ],
    edges: [
      ["cad", "geometry", "ingest", "geometry"],
      ["ingest", "data", "export", "input"]
    ]
  },
  // No coarsening_type here on purpose. This is the flat (single-level) arm, so
  // the key is inert -- and the value it used to carry, "none", is not one of
  // the four the spec accepts, so the config sheet's own dropdown could not
  // represent it. An inert key with an illegal value is worse than no key.
  // Mirrors configs/MeshGraphNets/deterministic/ex9/baseline/config_train_meshgraphnets.txt.
  physics: meshPipeline("MeshGraphNets flat (ex9 plasticity)", "model.meshgraphnets", {
    ...EX9_MGN, message_passing_num: "15", use_multiscale: "False"
  }),
  // Derived, not mirrored: there is no checked-in ex9 MeshGraphNets-V config
  // (its campaigns are the probabilistic ex1/ex2 sets). This is the flat MGN
  // recipe with the variational stage on. MeshGraphNets-V is meant for
  // one-to-many problems and ex9 is deterministic, so this template shows the
  // wiring, not a fitting use of the model.
  meshgraphnets_v: meshPipeline("MeshGraphNets-V variational (ex9)", "model.meshgraphnets-v", {
    message_passing_num: "15", latent_dim: "128", edge_var: "8",
    use_vae: "True", vae_latent_dim: "256", inference_samples: "32",
    batch_size: "4", learningr: "0.0001", use_amp: "True"
  }),
  // Mirrors configs/Transolver/deterministic/ex9/baseline/config_train_transolver3.txt.
  transolver: meshPipeline("Transolver (ex9 plasticity)", "model.transolver", {
    batch_size: "1", learningr: "0.001", weight_decay: "0.05", warmup_epochs: "25",
    std_noise: "0.01", use_amp: "True", use_multiscale: "False",
    coordinate_normalization: "centered_isotropic",
    latent_dim: "256", num_layers: "8", num_heads: "8", slice_num: "64", mlp_ratio: "2",
    attention_kernel: "slice_space", chunk_size: "4096", dropout: "0.0",
    temperature_init: "0.5", temperature_min: "0.1", temperature_max: "5",
    amortized_training: "False", amortized_cache_nodes: "0", amortized_query_nodes: "0",
    infer_mode: "direct", infer_chunk_size: "8192", write_test_predictions: "True",
    max_grad_norm: "1"
  }),
  // Mirrors configs/AB_UPT/deterministic/ex9/baseline/config_train_ab_upt.txt (the Transolver ex9 recipe with
  // the AB-UPT model block). use_world_edges is dropped: the AB-UPT spec rejects it (ABUPT-FOREIGN-KEY).
  ab_upt: meshPipeline("AB-UPT (ex9 plasticity)", "model.ab_upt", {
    batch_size: "1", learningr: "0.001", weight_decay: "0.05", warmup_epochs: "25",
    std_noise: "0.01", use_amp: "True", use_world_edges: undefined,
    coordinate_normalization: "centered_isotropic", coordinate_scale: "1000",
    latent_dim: "192", num_layers: "7", num_heads: "3", mlp_ratio: "4", decoder_norm: "False",
    anchor_nodes: "4096", query_nodes: "0", anchor_infer_nodes: "0", infer_chunk_size: "8192",
    geometry_supernodes: "1024", geometry_neighbors: "16", geometry_radius: "0", geometry_blocks: "1",
    optimizer: "adamw", write_test_predictions: "True", max_grad_norm: "1"
  }),
  // Grid/mode axes below are 2 entries, not 3: ex9 is a 2-D forging domain
  // (Geo-FNO plasticity, 987 cases x 20 states x 3131 nodes). A 3-entry
  // "64,64,64"/"16,16,16" grid was shipped here for a while -- it's internally
  // consistent (same length both sides) so it clears NOVAR-FNO-001 at the spec
  // layer, but it fits a 3rd axis that does not exist in this
  // dataset. Values below instead mirror
  // configs/Neural_Operator/deterministic/ex9/baseline/config_train_fno.txt.
  fno: meshPipeline("FNO (ex9 plasticity)", "model.fno", {
    ...EX9_OPERATOR,
    fno_variant: "mesh", fno_grid_resolution: "128, 32", fno_modes: "12, 12", fno_hidden_channels: "32",
    fno_layers: "4", fno_use_channel_mlp: "False", fno_norm: "none"
  }),
  // Mirrors configs/Neural_Operator/deterministic/ex9/baseline/config_train_deeponet.txt.
  // deeponet_sensor_resolution and deeponet_basis_dim were previously absent
  // here -- both NOVAR-REQ required, so this template failed preflight before
  // a user could even open it.
  deeponet: meshPipeline("DeepONet (ex9 plasticity)", "model.deeponet", {
    ...EX9_OPERATOR,
    deeponet_branch_source: "fixed_sensors", deeponet_sensor_resolution: "32, 16",
    deeponet_hidden_channels: "256", deeponet_branch_depth: "4", deeponet_trunk_depth: "4",
    deeponet_basis_dim: "128", deeponet_activation: "relu", deeponet_multi_output: "split_both",
    deeponet_max_branch_params: "100000000", infer_query_chunk_size: "16384"
  }),
  // Mirrors configs/Neural_Operator/deterministic/ex9/baseline/config_train_point_deeponet.txt.
  // point_feature_dim, pointnet_depth, and point_trunk_depth were previously
  // absent -- all three NOVAR-REQ required, same missing-required-field bug as
  // the other two operator templates above.
  point_deeponet: meshPipeline("Point-DeepONet (ex9 plasticity)", "model.point_deeponet", {
    ...EX9_OPERATOR, weight_decay: "0.00001",
    point_variant: "mesh_state", point_sensor_count: "0", point_sampling: "random",
    point_resample_each_epoch: "True", point_hidden_channels: "128", point_feature_dim: "128",
    pointnet_depth: "3", pointnet_activation: "relu", pointnet_norm: "batch",
    point_branch_merge: "sum", point_trunk_depth: "3", point_refiner_depth: "2",
    point_siren_omega0: "10", point_output_activation: "identity",
    infer_query_chunk_size: "16384"
  }),
  parametric: {
    name: "Parametric response estimation",
    nodes: [
      ["parameters", "source.parameters", 35, 295],
      ["dataset", "source.hdf5", 35, 55, { path: "dataset/deterministic/ex3_NASA_CRM_mlp_train.h5" }],
      // Same reason as meshPipeline: this template used to feed the *training*
      // table into the Inference block, so the shipped pipeline scored the MLP
      // on rows it had already fitted. The held-out split was sitting unused
      // next to it the whole time.
      ["infer_dataset_src", "source.hdf5", 35, 470, { path: "dataset/deterministic/ex3_NASA_CRM_mlp_test.h5" }],
      // input_var/output_var are stated rather than left to the user here, and
      // that is safe *only* because MLP is the suite's one tabular route
      // (dataset_kind=table_hdf5): the contract is X[S,N] -> Y[S,M] with no
      // cond_var rows, so 6 and 4 are literally X.shape[1] and Y.shape[1] of
      // dataset/deterministic/ex3_NASA_CRM_mlp_train.h5 (105 train / 44 held-out
      // NASA-CRM cases). Do not copy this to a mesh template -- there
      // input_var is NOT the feature-row count and hardcoding it reintroduces
      // the ex9 constant-target class of bug. Without these three keys the
      // shipped template failed preflight with CFG-REQ-001 x3 before the user
      // touched anything.
      ["mlp", "model.mlp", 330, 115, {
        dataset_dir: "../../dataset/deterministic/ex3_NASA_CRM_mlp_train.h5",
        infer_dataset: "../../dataset/deterministic/ex3_NASA_CRM_mlp_test.h5",
        input_var: "6", output_var: "4", split_seed: "42", val_interval: "5"
      }],
      ["train_metrics", "evaluate.training_metrics", 625, 430],
      ["inference", "run.inference", 625, 115],
      ["evaluation", "evaluate.predictions", 920, 115],
      ["export", "output.export", 1215, 115]
    ],
    edges: [
      ["parameters", "parameters", "dataset", "parameters"],
      ["dataset", "data", "mlp", "data"],
      ["parameters", "parameters", "mlp", "parameters"],
      ["mlp", "metrics", "train_metrics", "metrics"],
      ["infer_dataset_src", "data", "inference", "data"],
      ["mlp", "model", "inference", "model"],
      ["parameters", "parameters", "inference", "parameters"],
      ["inference", "prediction", "evaluation", "prediction"],
      ["infer_dataset_src", "data", "evaluation", "truth"],
      ["evaluation", "report", "export", "input"]
    ]
  },
  // The only other template touching sdfflow ("generative", below) assumes a
  // *pretrained* checkpoint already exists -- its model.sdfflow block is
  // configured in mode "sample", not "train". Before this template, SDFFlow
  // was the only mode among the suite's live routes with no from-scratch
  // pipeline: training it required hand-typing the merged VAE->FM route onto
  // a bare block. The trainer block takes the SDFFlow catalog defaults, which
  // mirror configs/SDFFlow/geometry_generation/ex1/baseline/config_train_sdfflow.txt's
  // merged `mode train` pipeline on the real deepjeb.h5 SDF dataset (2138 shapes),
  // then feeds the resulting checkpoint straight into a sample-mode CAD
  // generator to prove the trained model actually produces candidates --
  // the natural on-ramp into the "generative" design-optimization template.
  sdfflow_train: {
    name: "SDFFlow train (DeepJEB)",
    nodes: [
      ["dataset", "source.hdf5", 35, 70, { path: "dataset/geometry_generation/ex1_deepjeb.h5" }],
      ["trainer", "model.sdfflow", 330, 70, { mode: "train" }],
      ["train_metrics", "evaluate.training_metrics", 330, 390],
      ["generator", "run.cad_generator", 625, 70, { mode: "sample" }],
      ["export", "output.export", 920, 70]
    ],
    edges: [
      ["dataset", "data", "trainer", "data"],
      ["trainer", "metrics", "train_metrics", "metrics"],
      ["trainer", "model", "generator", "model"],
      ["generator", "candidates", "export", "input"]
    ]
  },
  generative: {
    // The name states the prerequisite because this template legitimately
    // preflights RED on a fresh checkout: its two SDFFlow checkpoints do not
    // exist until something trains them. "sdfflow_train" writes to exactly
    // these two paths, so running that first turns both errors green.
    name: "Design optimization (needs trained SDFFlow)",
    nodes: [
      ["parameters", "source.parameters", 35, 300],
      // The model block only provides the trained generator; what to generate
      // (and how to optimize) is set on the CAD Generator it feeds. `evaluate`
      // is a non-training mode, so neither Validate nor the pipeline Run
      // launches this block on its own.
      ["generator_model", "model.sdfflow", 35, 55, { mode: "evaluate" }],
      ["generator", "run.cad_generator", 330, 125],
      ["optimization", "optimize.design", 625, 125, {
        objectives: "volume,bbox_z", directions: "min,max", constraints: "watertight >= 1"
      }],
      ["export", "output.export", 920, 125]
    ],
    edges: [
      ["parameters", "parameters", "generator", "parameters"],
      ["generator_model", "model", "generator", "model"],
      ["generator", "candidates", "optimization", "candidates"],
      ["optimization", "selected", "export", "input"]
    ]
  },
  // Derived, not mirrored: the checked-in SAR configs target ex3 shell buckling
  // (configs/SAR/probabilistic/ex3/), which is not staged on a fresh checkout.
  // The trainer takes the SAR catalog defaults -- the ex3 architecture and
  // optimiser on ex1, the staged one-to-many set (one system = one tcool value,
  // its 8 seeds are the states). num_samples 8 matches those 8 draws per system.
  // Same two-source layout as meshPipeline, so the held-out file is visible.
  sar: {
    name: "SAR field ensembles (ex1 radiative layer)",
    nodes: [
      ["dataset", "source.hdf5", 35, 70, { path: "dataset/probabilistic/ex1_turbulent_radiative_layer.h5" }],
      ["infer_dataset_src", "source.hdf5", 35, 300, { path: "dataset/probabilistic/ex1_turbulent_radiative_layer_infer.h5" }],
      ["trainer", "model.sar", 330, 70, { mode: "train" }],
      ["train_metrics", "evaluate.training_metrics", 625, 390],
      ["inference", "run.inference", 625, 70, { num_samples: "8" }],
      ["evaluation", "evaluate.predictions", 920, 70],
      ["export", "output.export", 1215, 70]
    ],
    edges: [
      ["dataset", "data", "trainer", "data"],
      ["trainer", "metrics", "train_metrics", "metrics"],
      ["infer_dataset_src", "data", "inference", "data"],
      ["trainer", "model", "inference", "model"],
      ["inference", "prediction", "evaluation", "prediction"],
      ["infer_dataset_src", "data", "evaluation", "truth"],
      ["evaluation", "report", "export", "input"]
    ]
  },
  // Derived, not mirrored, for the same reason as sar's: the checked-in LDGN
  // configs target ex3 (configs/LDGN/probabilistic/ex3/), not staged on a fresh
  // checkout. The trainer takes the LDGN catalog defaults (the ex3 recipe on ex1).
  ldgn: {
    name: "LDGN field ensembles (ex1 radiative layer)",
    nodes: [
      ["dataset", "source.hdf5", 35, 70, { path: "dataset/probabilistic/ex1_turbulent_radiative_layer.h5" }],
      ["infer_dataset_src", "source.hdf5", 35, 300, { path: "dataset/probabilistic/ex1_turbulent_radiative_layer_infer.h5" }],
      ["trainer", "model.ldgn", 330, 70, { mode: "train" }],
      ["train_metrics", "evaluate.training_metrics", 625, 390],
      ["inference", "run.inference", 625, 70, { num_samples: "8" }],
      ["evaluation", "evaluate.predictions", 920, 70],
      ["export", "output.export", 1215, 70]
    ],
    edges: [
      ["dataset", "data", "trainer", "data"],
      ["trainer", "metrics", "train_metrics", "metrics"],
      ["infer_dataset_src", "data", "inference", "data"],
      ["trainer", "model", "inference", "model"],
      ["inference", "prediction", "evaluation", "prediction"],
      ["infer_dataset_src", "data", "evaluation", "truth"],
      ["evaluation", "report", "export", "input"]
    ]
  },
  blank: { name: "Untitled pipeline", nodes: [], edges: [] }
};

export const STUDIO_SECTIONS = {
  geometry: {
    label: "Geometry", icon: "cad", color: "#4c7f71", note: "Shape generation and response",
    title: "Geometry Explorer", description: "Generate shapes from saved SDFFlow models, then mesh a DeepJEB bracket and predict its Z displacement with HI-MGN.",
    cards: [
      ["Continuous shape generation", "cad", "native", "Drag between two noise endpoints and generate a fresh surface with the selected Car, DeepJEB, or MCB model.", ["SDFFlow", "slider", "three profiles"]],
      ["DeepJEB structural response", "model", "native", "Build the registered surface graph, run the saved HI-MGN checkpoint, and inspect signed Z displacement in millimeters.", ["surface graph", "HI-MGN", "u_z"]]
    ]
  },
  data: {
    label: "Data", icon: "data", color: "#3c7193", note: "Geometry, datasets, conditions",
    title: "Data workspace", description: "Curate every object entering a pipeline, inspect individual samples, preserve split provenance, and expose exact HDF5 contracts.",
    cards: [
      ["HDF5 dataset catalog", "data", "native", "Samples, geometry, topology, fields, timesteps, splits, statistics, and parameter bindings.", ["mesh HDF5", "table HDF5", "SDF HDF5"], "source.hdf5"],
      ["SimulGen fixed-geometry gate", "data", "native", "Verify uniform node count N and timestep count T before SimulGen-VAE training or reconstruction.", ["fixed N", "fixed T", "field rows"], "model.simulgenvae"],
      ["Condition sources", "parameters", "adapter", "CSV rows or condition images ordered to match sorted SimulGen sample IDs.", ["csv", "image", "ordering"], "source.parameters"],
      ["Geometry ingest", "prepare", "native", "Convert STEP, IGES, STL, PLY, or OBJ into the shared graph and point-cloud HDF5 contract.", ["CAD", "Gmsh", "trimesh"], "prep.geometry"],
      ["Dataset compatibility", "prepare", "native", "Inspect shapes, feature counts, node types, fields, and model-specific compatibility before execution.", ["schema", "diagnostics", "preflight"], "source.hdf5"],
      ["Immutable parameter overlays", "parameters", "adapter", "Apply verified parameter changes without rewriting the source HDF5 artifact.", ["binding", "range guard", "lineage"], "source.parameters"]
    ]
  },
  experiments: {
    label: "Experiments", icon: "evaluate", color: "#1f7c66", note: "Training, sweeps, sessions",
    title: "Experiment workspace", description: "Training is durable work. Track sessions, GPU resources, checkpoints, stage reuse, comparisons, and restartable lineage.",
    cards: [
      ["Train Metrics", "evaluate", "native", "Plot every metric discovered in actual model-run logs, then include or exclude individual series.", ["all by default", "per-metric toggle", "actual logs"], "evaluate.training_metrics"],
      ["SimulGen staged training", "model", "native", "Train the merged VAE → latent-conditioner pipeline or execute either stage independently.", ["train", "train_vae", "train_lc"], "model.simulgenvae"],
      ["Stage compatibility", "model", "native", "Reuse completed VAE/LC checkpoints only when stage metadata and configuration remain compatible.", ["skip completed", "VAE", "LC"], "model.simulgenvae"],
      ["Hyperparameter sweeps", "parameters", "adapter", "Schedule child configurations and compare validation, resource, and reconstruction metrics.", ["grid", "random", "parent/child"]],
      ["Resource and VRAM", "system", "adapter", "Measure real peak allocated memory, throughput, batch feasibility, and multi-GPU behavior.", ["peak allocated", "DDP", "FSDP"]],
      ["Cross-model comparison", "evaluate", "native", "Compare graph-connected run histories, then rank selected held-out outputs only when their metric and test set are genuinely comparable.", ["multiple runs", "same test set", "lineage"], "evaluate.compare"]
    ]
  },
  optimization: {
    label: "Optimization", icon: "optimize", color: "#8a613b", note: "Objectives, constraints, Pareto",
    title: "Generated-design evaluation and optimization", description: "Turn candidate galleries into engineering decisions while keeping geometry evidence, physics predictions, constraints, Pareto trade-offs, and verification separate.",
    cards: [
      ["Geometry feasibility", "prepare", "adapter", "Consume explicit geometry-check columns from the selected candidate CSV as hard constraints.", ["CSV gate", "condition column", "traceable"], "optimize.design"],
      ["Surrogate evaluation", "model", "adapter", "Consume actual outputs from linked inference or benchmark runs; the optimizer does not invent physics scores.", ["actual CSV", "multi-model", "lineage"], "optimize.design"],
      ["Objectives and constraints", "parameters", "native", "Select numeric columns, min/max direction, hard inequalities, and a top-k budget.", ["min/max", "inequalities", "columns"], "optimize.design"],
      ["Pareto and diversity", "optimize", "native", "Compute the feasible non-dominated set and crowding-distance top-k from actual numeric rows.", ["Pareto front", "top-k", "crowding"], "optimize.design"],
      ["Iterative search", "run", "native", "SDFFlow mode optimize: CMA-ES over the generator's flow-matching noise under an evaluation budget, each candidate generated, meshed, and analyzed by FEA or the HI-MGN surrogate.", ["CMA-ES", "opt_budget", "FEA or surrogate"], "run.cad_generator"],
      ["Solver verification", "prepare", "native", "Re-solve the winner, best baseline, and typical baseline with the real solver: an FEA search re-meshes them at opt_verify_*; a surrogate search re-solves them with tet4 FEA when opt_fea_verify is set, and the report sets surrogate against solver.", ["re-solve", "opt_fea_verify", "surrogate vs FEA"], "run.cad_generator"]
    ]
  },
  evaluation: {
    label: "Evaluation", icon: "evaluate", color: "#1f7c66", note: "Field metrics and errors",
    title: "Prediction evaluation", description: "Compare real rollout or reconstructed HDF5 fields against a real ground-truth HDF5 file and persist per-sample evidence.",
    cards: [
      ["Relative L2", "evaluate", "native", "Global per-sample field norm error with a finite-value mask and explicit field-row selection.", ["relative L2", "per sample", "actual arrays"], "evaluate.predictions"],
      ["Absolute errors", "evaluate", "native", "MAE, RMSE, and maximum absolute error over matched feature, timestep, and node dimensions.", ["MAE", "RMSE", "max error"], "evaluate.predictions"],
      ["Explained variance", "evaluate", "native", "R² with mean, median, p95, minimum, and maximum aggregation.", ["R²", "aggregate", "JSON"], "evaluate.predictions"]
    ]
  },
  comparison: {
    label: "Compare", icon: "evaluate", color: "#5e6f90", note: "Rank actual model results",
    title: "Cross-model comparison", description: "Resolve graph-connected run histories by persisted node lineage, and separately rank user-selected benchmark or evaluation CSV group means.",
    cards: [
      ["CSV mean ranking", "evaluate", "native", "Choose the grouping column, numeric metric, and min/max direction; matching finite observations are averaged before ranking. The user remains responsible for selecting comparable evidence.", ["CSV", "mean", "evidence"], "evaluate.compare"],
      ["Benchmark handoff", "evaluate", "native", "Use checked comparison.csv artifacts from benchmark campaigns without copying values into the UI.", ["benchmark", "evidence", "JSON"], "evaluate.compare"]
    ]
  },
  export: {
    label: "Export", icon: "output", color: "#596560", note: "Copy or archive artifacts",
    title: "Artifact export", description: "Copy a selected real file or ZIP a selected artifact directory into the isolated frontend runtime and download it.",
    cards: [
      ["Export file", "output", "native", "Copy a real HDF5, CSV, JSON, checkpoint, or report while preserving the source artifact.", ["copy", "provenance", "download"], "output.export"],
      ["Export directory", "output", "native", "Create a ZIP archive under studio/runtime/exports for multi-file inference and geometry outputs.", ["ZIP", "folder", "download"], "output.export"]
    ]
  },
  models: {
    label: "Models", icon: "model", color: "#76568e", note: "Routes, keys, checkpoints",
    title: "Model and checkpoint workspace", description: "Browse every installed route, its real mode and configuration contract, checkpoint compatibility, dataset requirements, and intended engineering use.",
    modelCards: true
  },
  benchmarks: {
    label: "Campaigns", icon: "evaluate", color: "#8a613b", note: "Checked-in configs and preflight",
    title: "Benchmark campaign workspace", description: "Inspect, preflight, and load the checked-in cross-method campaign roster. A present or passing config is not evidence that its dataset was staged, training ran, or a published result was reproduced.",
    cards: [
      ["Cross-method roster", "evaluate", "adapter", "Browse every train/infer config pair named by configs/campaigns/dataset_matrix/manifest.json.", ["manifest", "ex1-ex9", "config"]],
      ["Native preflight", "evaluate", "native", "Run the launcher contract checks for one checked-in config before loading it into the graph.", ["validation", "warnings", "errors"]],
      ["Evidence boundary", "output", "adapter", "Campaign membership and preflight status do not create a score or validate a scientific claim.", ["not executed", "no score", "lineage"]]
    ]
  },
  artifacts: {
    label: "Artifacts", icon: "artifact", color: "#68736e", note: "Fields, geometry, models",
    title: "Artifact workspace", description: "Search typed outputs across pipelines, inspect individual samples, compare versions, and follow provenance to the producing block and run.",
    cards: [
      ["SimulGen model bundles", "model", "native", "VAE and latent-conditioner checkpoints with stage, architecture, scaling, and config metadata.", ["vae.pth", "lc.pth", "compatibility"], "source.checkpoint"],
      ["Reconstructed fields", "artifact", "native", "Per-sample field reconstruction, ground truth, MSE, timestep player, and HDF5 export.", ["field", "truth", "MSE"], "run.inference"],
      ["Generated CAD", "artifact", "native", "Candidate gallery, geometry checks, conditions, latent provenance, and selection state.", ["STL", "gallery", "validity"], "run.cad_generator"],
      ["Evaluation reports", "evaluate", "adapter", "Metrics, error maps, distributions, worst samples, and exported evidence.", ["CSV", "JSON", "HTML"], "evaluate.predictions"],
      ["Optimization reports", "optimize", "native", "Fixed-batch candidate status, constraints, Pareto set, crowding selection, and source-row provenance.", ["Pareto", "top-k", "provenance"], "optimize.design"],
      ["Use in pipeline", "run", "adapter", "Insert a compatible concrete source block from any pinned artifact version.", ["typed source", "pinned", "lineage"]]
    ]
  },
  deploy: {
    label: "Deploy", icon: "output", color: "#4d6874", note: "Executable and API handoff",
    title: "Deployment workspace", description: "Package validated saved models for portable inference or publish them behind governed, versioned APIs.",
    cards: [
      ["Inference bundle", "output", "native", "CPU-oriented, family-detecting standalone inference with parity and limitations reports.", ["portable", "family detect", "parity"]],
      ["Build .exe", "output", "native", "PyInstaller one-folder executable for a no-Python Windows target.", ["Windows", "CPU", "smoke test"]],
      ["SimulGen bundle", "model", "adapter", "Package the VAE + LC checkpoints, condition schema, scaling, and reconstruction entrypoint together.", ["dual checkpoint", "condition schema", "field output"], "model.simulgenvae"],
      ["Local inference API", "output", "adapter", "Run family-detected CPU inference through POST /api/inference/run with job status, logs, and cancellation.", ["REST", "jobs", "health"], "deploy.api"],
      ["Model contract", "docs", "roadmap", "Generate request/response schema from checkpoint feature and condition metadata.", ["schema", "validation", "examples"]],
      ["Deployment audit", "system", "roadmap", "Retain versions, health, requests, resource limits, and rollback evidence.", ["governance", "audit", "health"]]
    ]
  },
  system: {
    label: "System", icon: "system", color: "#5a746b", note: "Environments, GPUs, diagnostics",
    title: "System workspace", description: "Understand interpreters, environments, dependencies, CUDA devices, resources, and diagnostic health before running expensive work.",
    cards: [
      ["Installation health", "system", "native", "Registry, repository, entrypoint, imports, config examples, and native probe status.", ["live registry", "entrypoints", "imports"]],
      ["Environment routing", "system", "native", "Suite interpreter plus repository-root-relative backend interpreters.", ["Windows", "Ubuntu", "venv"]],
      ["GPU inventory", "system", "adapter", "Device model, VRAM, CUDA capability, allocated/reserved memory, and owning processes.", ["CUDA", "VRAM", "process"]],
      ["SimulGen parallel modes", "model", "native", "Single GPU, in-process DDP, and FSDP selection with GPU-count warnings.", ["single", "ddp", "fsdp"], "model.simulgenvae"],
      ["Config audit", "prepare", "native", "Parse and validate every checked-in config with exact diagnostic codes, run below.", ["parse", "spec", "paths"]],
      ["Diagnostic layers", "system", "native", "Graph, config, route, filesystem, environment, dataset, checkpoint, native dry-run, and command.", ["deep links", "fix hints", "JSON"]]
    ]
  },
  docs: {
    // docCards: the badge follows the live document count when the server is up,
    // because that is what this section actually shows. The cards below render
    // only in the offline fallback.
    docCards: true,
    label: "Docs", icon: "docs", color: "#377264", note: "Methods, configs, datasets",
    title: "Documentation workspace", description: "Open contextual method, configuration, dataset, inference, benchmark, and implementation documentation without leaving Studio.",
    cards: [
      ["SimulGen-VAE README", "docs", "native", "Overview, architecture, training concepts, data conditioning, performance, and troubleshooting.", ["methods/SimulGenVAE/README.md", "method"], "model.simulgenvae"],
      ["SimulGen method doc", "docs", "native", "Hierarchical latent design, VAE/LC components, data contract, training pipeline, losses, and limitations.", ["docs/methods/12_SimulGenVAE.md", "architecture"], "model.simulgenvae"],
      ["SimulGen checked configs", "docs", "native", "Merged train, VAE-only, LC-only, and reconstruction examples matching the live route.", ["4 modes", "flat config", "examples"], "model.simulgenvae"],
      ["Configuration reference", "docs", "native", "Suite-wide keys, modes, validation semantics, path resolution, and examples.", ["docs/CONFIGURATION.md", "spec"]],
      ["Dataset format", "docs", "native", "Shared mesh HDF5 groups, shapes, field conventions, splits, and metadata.", ["docs/reference/DATASET_FORMAT.md", "HDF5"]],
      ["Studio boundary", "docs", "native", "The Studio lives in studio/; narrow checkpoint-family and portable-routing compatibility fixes preserve truthful native integration.", ["studio/", "local bridge", "native routes"]]
    ]
  }
};

export const CONFIG_SECTIONS = ["Required", "Data & output", "Architecture", "Training", "Resources & runtime", "Inference & evaluation", "Optimization", "Advanced", "Inactive / rejected"];

export const HELP = {
  // SAR (ai_cae4all/specs/sar.py; methods/SAR/README.md has the upstream mapping).
  split_group_attr: "SAR / LDGN: per-sample metadata attribute that names the system (geometry). Samples sharing its value are one system's states; the train/val/test split is made over these groups, so no geometry sits on both sides. ex3 uses shape_idx.",
  draws_per_epoch: "SAR / LDGN: how many states (draws) of each training system one epoch visits. Upstream draws one random state per system per epoch (1).",
  val_draws_per_geometry: "SAR / LDGN: states per validation system used for the logged validation loss. Validation is reported only; it does not drive the LR schedule (upstream schedules on the training loss).",
  rel_pos_ratios: "LDGN: the coarsening radius of each scale level as a multiple of edge_attr_r (upstream MeshCoarsening rel_pos_scaling / r). Unset = upstream Wing 1, 2, 4, 8, 13.33, 26.67; upstream Ellipse uses 1, 3, 7.5, 15. Stored in the VGAE checkpoint; the LDGN stage and sampling reuse it.",
  target_scaling: "SAR / LDGN: how each generated channel is scaled over the training split. minmax (the default, upstream ScaleAttr) maps it to [-1, 1]; standard (a deviation from upstream) subtracts the mean and divides by the standard deviation, so a channel whose range is set by a few outliers keeps its weight in the loss. Stored in the VAE checkpoint; the second stage and sampling reuse it.",
  edge_attr_r: "SAR / LDGN: the length r that edge vectors are divided by (upstream ScaleEdgeAttr). auto = half the mean training edge length. LDGN scales its coarsening radii by the same r.",
  dense_attention: "SAR: run the vendored Transolver's slice attention as one dense matmul (faster, more memory) instead of upstream's per-graph loop. Same maths either way.",
  grad_clip: "SAR / LDGN: gradient-norm clip value for both stages; blank = no clipping (SAR upstream). LDGN upstream clips at 1.",
  viz_num_samples: "SAR / LDGN: samples drawn for the periodic test picture (test_interval) of the second stage.",
  vae_num_layers: "SAR VAE: message-passing layers of the single-scale graph VAE (one integer; upstream Wing 2).",
  vae_d_model: "SAR VAE: hidden width of the graph VAE.",
  vae_latent_features: "SAR / LDGN VAE: channels of the per-node latent the second stage generates. Blank = the upstream default (LDGN Wing 1).",
  vae_dropout: "SAR / LDGN VAE: dropout inside the graph VAE.",
  vae_kl_weight: "SAR VAE: KL weight of the VAE loss (upstream 1e-6, i.e. nearly an autoencoder).",
  vae_noise_std: "SAR VAE: std of the Gaussian noise added to the latent before decoding during training.",
  vae_grad_accum: "SAR / LDGN VAE: batches accumulated per optimizer step; the effective batch is vae_batch_size x vae_grad_accum (SAR upstream 32 x 2, ex3 2 x 32; LDGN upstream 32 x 1, ex3 2 x 16).",
  vae_lr_factor: "SAR / LDGN: ReduceLROnPlateau factor applied to the VAE learning rate when the training loss stalls.",
  vae_lr_patience: "SAR / LDGN: epochs without training-loss improvement before the VAE learning rate drops.",
  vae_lr_threshold: "SAR / LDGN: the VAE stage ends once its learning rate falls below this value (upstream stopping rule); vae_training_epochs is only a cap.",
  sar_num_iters: "SAR: number of scales (coarse to fine) the model generates in turn. Fixed by the checkpoint; sample_steps must list one value per scale.",
  sar_num_cond_layers: "SAR: Transolver layers of the condition encoder.",
  sar_num_ar_layers: "SAR: Transolver layers of the scale-autoregressive trunk.",
  sar_num_sampler_layers: "SAR: Transolver layers of the per-scale flow-matching sampler.",
  sar_d_model: "SAR: hidden width of every SAR Transolver.",
  sar_num_slices: "SAR: physics-attention slices per Transolver layer.",
  sar_num_heads: "SAR: attention heads per Transolver layer.",
  sar_dropout: "SAR: dropout inside the SAR model.",
  sar_noise_std: "SAR: std of the Gaussian noise added to the already-generated coarser-scale latents during training, for robustness to error accumulation across scales.",
  sar_sampler_batch_size: "SAR: flow-matching (noise, time) draws per training state at each scale (upstream 4).",
  sar_training_epochs: "SAR stage epoch cap. Upstream stops on sar_lr_threshold instead; this only bounds wall-clock.",
  sar_batch_size: "SAR stage: systems per batch. Memory scales with the largest graph in the batch.",
  sar_grad_accum: "SAR stage: batches accumulated per optimizer step (upstream 8 x 4; ex3 2 x 16).",
  sar_learningr: "SAR stage learning rate (upstream 1e-3).",
  sar_lr_factor: "SAR: ReduceLROnPlateau factor applied to the SAR learning rate when the training loss stalls.",
  sar_lr_patience: "SAR: epochs without training-loss improvement before the SAR learning rate drops.",
  sar_lr_threshold: "SAR: the SAR stage ends once its learning rate falls below this value (upstream stopping rule).",
  vae_log_file_dir: "SAR / LDGN: VAE-stage log. Blank = train_vae.log beside log_file_dir.",
  sar_log_file_dir: "SAR: SAR-stage log. Blank = train_sar.log beside log_file_dir.",
  // LDGN (ai_cae4all/specs/ldgn.py; methods/LDGN/README.md has the upstream mapping).
  vae_depths: "LDGN VAE: message-passing blocks per scale of the multi-scale graph VAE, fine to coarse (upstream Wing 2, 2, 1). Its length is the number of VAE scales; the latent lives on the coarsest.",
  vae_fnns_depth: "LDGN VAE: layers of every MLP inside the graph VAE.",
  vae_fnns_width: "LDGN VAE: hidden width of the graph VAE (upstream Wing 126).",
  vae_aggr: "LDGN VAE: message aggregation (sum or mean).",
  vae_norm_latents: "LDGN VAE: batch-normalize the latent (no affine) so the diffusion stage sees unit-scale codes, as upstream.",
  vae_kl_reg: "LDGN VAE: KL weight of the VAE loss (upstream 1e-6, i.e. nearly an autoencoder).",
  ldgn_depths: "LDGN: message-passing blocks per scale of the denoiser, starting at the VAE's coarsest scale (upstream Wing 1, 2, 2, 2). Both stages build len(vae_depths) + len(ldgn_depths) - 1 scales.",
  ldgn_fnns_depth: "LDGN: layers of every MLP inside the denoiser.",
  ldgn_fnns_width: "LDGN: hidden width of the denoiser (upstream Wing 128).",
  ldgn_aggr: "LDGN: message aggregation of the denoiser (sum or mean).",
  ldgn_dropout: "LDGN: dropout inside the denoiser.",
  ldgn_diffusion_steps: "LDGN: DDPM steps the denoiser is trained on (upstream 1000). Keep it at 1000: the linear schedule clips its betas, and below about 50 steps sampling returns NaN.",
  ldgn_schedule: "LDGN: DDPM noise schedule (linear, as upstream, or cosine).",
  ldgn_learnable_variance: "LDGN: the denoiser also predicts the reverse-step variance (upstream True, trained by the hybrid loss).",
  ldgn_lambda_vlb: "LDGN: weight of the variational-bound term in the hybrid loss (upstream 1e-3).",
  ldgn_step_sampler: "LDGN: how training draws the diffusion step: importance (upstream, by the loss history per step) or uniform.",
  ldgn_training_epochs: "LDGN stage epoch cap. Upstream stops on ldgn_lr_threshold instead; this only bounds wall-clock.",
  ldgn_batch_size: "LDGN stage: systems per batch. Memory scales with the largest graph in the batch.",
  ldgn_grad_accum: "LDGN stage: batches accumulated per optimizer step (upstream 32 x 1; ex3 2 x 16).",
  ldgn_learningr: "LDGN stage learning rate (upstream 1e-4).",
  ldgn_lr_factor: "LDGN: ReduceLROnPlateau factor applied to the LDGN learning rate when the training loss stalls.",
  ldgn_lr_patience: "LDGN: epochs without training-loss improvement before the LDGN learning rate drops.",
  ldgn_lr_threshold: "LDGN: the LDGN stage ends once its learning rate falls below this value (upstream stopping rule).",
  ldgn_log_file_dir: "LDGN: LDGN-stage log. Blank = train_ldgn.log beside log_file_dir.",
  sample_step_schedule: "LDGN: how the sample_steps DDPM steps are spaced over the trained ones (linear, as the upstream Wing notebook, or exp).",
  sample_steps: "SAR: flow-matching steps per scale, coarse to fine (upstream Wing 20, 11, 2), or one value for every scale. LDGN: one integer, the DDPM steps sampled out of ldgn_diffusion_steps (upstream Wing 50 of 1000).",
  sample_batch_size: "SAR / LDGN: samples generated in one forward pass while sampling.",
  sample_seed: "SAR / LDGN: seed of the sampling noise in mode inference and the periodic picture.",
  sample_scope: "SAR / LDGN: geometry draws one num_samples ensemble per (geometry, condition rows) and credits it to every scene of that geometry; neither model conditions on anything else, so they share one distribution. scene draws a fresh ensemble per scene (cost x scenes).",
  save_rollouts: "Also write one rollout HDF5 per (scene, sample) in the MeshGraphNets-V layout. Evaluate Predictions scores these files; the spread histogram needs only eval_dataset.",
  spread_channel: "Generated channel(s), 0-based within the output rows, that the spread histogram reduces per realization (see spread_stat).",
  spread_label: "Axis label for the spread histogram.",
  model: "Exact live registry ID. The display name may be friendlier, but saved config uses this route.",
  mode: "Only modes accepted by the selected live route are listed.",
  dataset_dir: "Input HDF5 path, resolved relative to the method repository by existing launcher rules.",
  infer_dataset: "Held-out HDF5 read by mode inference (and by the periodic test pass). Keep it a different file from dataset_dir, or the score measures memorization.",
  modelpath: "Checkpoint path: written by mode train, read by mode inference. Relative to the method directory, so it is spelled ../../output/...",
  input_var: "Number of state rows after the three coordinate rows. On mesh routes it is NOT the feature-row count when cond_var rows follow; for MLP it is X.shape[1].",
  output_var: "Number of predicted rows. Must equal input_var for T>1 autoregressive rollouts; for MLP it is Y.shape[1].",
  training_epochs: "Total training epochs for single-stage routes and for SimulGen train_vae/train_lc and SDFFlow train_vae/train_fm.",
  batch_size: "Samples per optimizer step (per GPU under DDP). On variable-size meshes memory scales with the largest graph in the batch.",
  write_preprocessing: "Write train-derived normalizers back into the source HDF5. MeshGraphNets-family default is ON; the Studio templates turn it off so the shared dataset stays read-only.",
  use_node_types: "Append a one-hot of the trailing node-type row to the node inputs. The row is copied through a rollout and never predicted.",
  use_vae: "Turn on the variational latent. MeshGraphNets-V defaults it False natively, which silently trains a deterministic model.",
  prior_family: "Conditional prior over the latent: fm (flow matching) or gmm (Gaussian mixture).",
  prior_fm_solver: "ODE solver for the flow-matching prior: heun (2nd order, default) or euler.",
  inference_sampler: "Where inference draws z: prior (the trained conditional prior, default) or normal (z ~ N(0, I) from the same checkpoint, the prior ablation).",
  prior_fm_velocity_arch: "Velocity network of the flow-matching prior: mlp (default) or residual_film (prior_fm_blocks residual blocks, FiLM-conditioned on the graph context and t). Fixed by the checkpoint.",
  prior_fm_moments: "Give the FM prior a condition-dependent Gaussian base (mean/scale head) instead of N(0, I). Fixed by the checkpoint.",
  prior_moment_calibration_epochs: "With prior_fm_moments, the first N epochs of the prior-only tail (from prior_freeze_epoch) fit only the moment head; the remaining tail epochs fit only the velocity field. 0 = both together.",
  z_conditioning: "How the latent enters the processor: concat (legacy fuser) or adaln (AdaLN-Zero modulation).",
  spread_stat: "How spread_channel is reduced to one number per realization for the spread histogram: range (max - min), mean or std of one channel, or mag_max — the largest per-node vector magnitude over a list of channels (spread_channel 0, 1, 2 = max total displacement). range is degenerate on displacement-driven fields.",
  latent_reg: "MeshGraphNets-V regularizer pulling the posterior toward N(0, I): mmd (batch-level, weight lambda_mmd) or kl (per-sample KL, weight kl_weight).",
  latent_ch: "Channels of the local latent z_l on every coarsest node (latent_type local/hybrid). Checkpoint architecture.",
  local_inject: "Which V-cycle levels read the local latent z_l (latent_type local/hybrid). all (default): every level, a finer node reading its coarsest ancestor's z_l. coarsest: only the coarsest level; finer levels see zeros in the z_l columns, so with hybrid they are conditioned on z_g alone. Same parameters, so a checkpoint loads under either value.",
  local_dropout: "Training-only share of graphs whose local latent z_l the processor does not see (latent_type hybrid only, default 0 = off). Each graph of a training batch gets zeros in place of its z_l with this probability, so it has to be reconstructed from the global latent z_g alone; without it z_l carries the whole draw and z_g is ignored. The regularizer and the prior's targets keep the full z_l. Range [0, 1); eval, inference and sampling never withhold. Adds no weights, so a checkpoint loads with any value.",
  local_warmup_epochs: "Training only (latent_type hybrid, single GPU): for the first N epochs every graph's z_l is withheld from the processor, so it learns to read z_g first. Checkpoint selection restarts when z_l comes in. 0 (default) = off.",
  zg_anchor_weight: "Training only (latent_type hybrid, needs local_warmup_epochs > 0): weight of a per-sample KL keeping each training sample's z_g posterior near the one it had when the warmup ended, so z_l cannot take over what z_g learned. 0 (default) = off.",
  posterior_max_std_g: "Cap on the posterior std of the global latent z_g (latent_type global/hybrid); 0 (default) = no cap. Must be >= posterior_min_std; equal to it pins the z_g std. Persisted in the checkpoint.",
  prior_fm_time_power: "Flow time density of the FM prior: training draws t = u^p and the sampler steps are dense at the same end. 1 (default) = uniform; 2 or 3 put more of both near the noise end, where the share of each outcome is decided. Inference uses the trained value.",
  mmd_cond_width: "latent_reg mmd only: compare (input, z) with (input, N(0,I)) so q(z | geometry) is pushed to N(0,I) for every geometry, not only on average. Width of the input kernel times the median distance between two graphs; small = only near-identical inputs are compared, large = the plain MMD. 0 (default) = plain MMD. Training only.",
  lambda_mmd_g: "MMD weight of the global latent z_g (latent_type hybrid, latent_reg mmd). Defaults to lambda_mmd; 0 drops the z_g MMD, leaving z_g shaped by reconstruction and the prior only. lambda_mmd still weighs z_l.",
  prior_arch: "Velocity network of the coarse-level flow prior (latent_type local/hybrid). gnn (default): message passing over the coarsest graph plus a pooled z_g token. transformer: full attention over every coarsest node (+ one token per z_g slot), AdaLN-conditioned on t and the pooled context; depth prior_fm_blocks, width prior_velocity_hidden_dim, heads prior_tf_heads. Checkpoint architecture.",
  prior_param: "What the coarse flow prior's head predicts (latent_type local/hybrid). velocity (default): the flow velocity. x: the clean latent z1, converted to a velocity for training and sampling. Checkpoint architecture.",
  prior_trunk: "Where the coarse flow prior's per-coarse-node condition comes from (latent_type local/hybrid). fine (default): prior_mp_layers blocks of its own on the fine mesh, then the cluster mean, so a coarse node knows its own cluster and a few-hop rim. multiscale: the same blocks, then a pool plus prior_mp_layers more blocks on every coarser level (its own descending arm, trained by the prior loss). decoder: no trunk of its own; it reads the simulator's descending arm with the latent set to zero, without gradient, so the prior loss does not train those features. Checkpoint architecture.",
  stochastic_mode: "How MeshGraphNets-V draws z (use_vae True). vae (default): a posterior encoder in training and a learned prior at inference. noise: z ~ N(0, I) in training and inference alike, with no encoder and no prior; each batch runs noise_draws forwards with independent z and trains on their fair CRPS. latent_type still sets the z layout. Every encoder, regularizer and prior key is ignored. Checkpoint architecture.",
  noise_draws: "Forwards per batch with independent z ~ N(0, I) when stochastic_mode is noise (default 4, at least 2: the CRPS spread term compares draws). Training compute and activation memory grow about linearly with it.",
  noise_loss: "Training loss of stochastic_mode noise. crps (default): fair CRPS per node and feature, a sum of marginal scores. energy: fair energy score per graph, where a graph's whole output field is one vector, so the loss also sees how the draws co-vary across nodes. Training only; validation and best_by crps are unchanged.",
  prior_tf_heads: "Attention heads of the transformer coarse prior (prior_arch transformer only, default 4). Must divide the prior velocity width. Checkpoint architecture.",
  prior_tf_dropout: "Training-only dropout of the transformer coarse prior (prior_arch transformer only, default 0 = off): on the attention weights and on both residual branches of every block. Range [0, 1); eval, inference and sampling never drop. Adds no weights, so a checkpoint loads with any value. 0.1 is the usual transformer setting; 0.3 is strong.",
  prior_fm_draws: "Noise/time draws per posterior sample in the coarse flow prior's training loss (latent_type local/hybrid, default 1). K > 1 regresses K (z0, t) pairs per sample, costing K prior passes per step.",
  prior_cond_noise: "Training-only noise on the coarse flow prior's condition (latent_type local/hybrid, default 0 = off). Adds Gaussian noise of this fraction of each context row's RMS to the trunk features the prior reads, so it cannot memorize the training geometries; sampling sees the clean context. 0.1 is a mild setting.",
  vae_local_mp_layers: "Message-passing depth of the coarse-node posterior head that emits z_l (latent_type local/hybrid). Checkpoint architecture.",
  kl_weight: "KL weight. MeshGraphNets-V (latent_reg kl): weight of the per-sample KL to N(0, I), averaged per latent coordinate, default 1e-3. SDFFlow VAE: too high collapses the posterior toward the prior (reconstructions lose detail); too low makes the latent space hard for the flow model to cover.",
  fm_arch: "Flow-matching trunk: mlp or dit. dit attends across latent tokens, so it needs latent_tokens > 1.",
  gpu_ids: "CUDA device index, or a comma-separated list to train on several GPUs where the method supports it (see parallel_mode). Indices are physical: nothing in the suite remaps CUDA_VISIBLE_DEVICES.",
  vae_modelpath: "VAE checkpoint path. SimulGen uses it across VAE/LC stages; SDFFlow uses it to decode latent shapes; SAR writes it in train/train_vae and reads it in train_sar/inference (the SAR model samples in its latent space); LDGN writes it in train/train_vae and reads it in train_ldgn only (the LDGN checkpoint carries the frozen VAE).",
  fm_modelpath: "SDFFlow flow-matching checkpoint. It defines the learned latent distribution used by sample, interpolate, and optimize modes.",
  lc_modelpath: "SimulGen latent-conditioner checkpoint output for train/train_lc and input for reconstruct.",
  num_filter_enc: "Space-separated progressive VAE encoder widths; hierarchical levels equal length minus one.",
  // Periodic training visualization. Every training route writes a picture at
  // test_interval; what it draws differs by what the method predicts.
  test_interval: "Epoch cadence for the periodic test/visualization pass. Costs one extra forward over a few samples, so it is normally much larger than val_interval.",
  display_testset: "Write the periodic picture. Mesh routes: HDF5 + a 2x2 predicted/truth comparison PNG on the reconstructed surface. MLP: a held-out parity plot. SimulGen-VAE: truth/reconstruction/error field images. SDFFlow: a strip of the reconstructed (VAE) or generated (FM) shapes.",
  display_trainset: "Also run the periodic pass over a few TRAINING samples, written under a train/ prefix. Train and held-out pictures side by side separate underfitting from a generalization gap.",
  plot_feature_idx: "Which output channel the mesh PNG colours (-1 = last). One channel per picture, so point it at a channel that is not identically zero.",
  plot_dpi: "Raster resolution of the rendered PNGs.",
  plot_max_points: "Cap on scatter points in the MLP parity plot (0 = no cap); a subsample keeps a large held-out split legible.",
  plot_max_faces: "Cap on triangles drawn per SDFFlow panel (0 = no cap). Thinning only affects the picture, never the exported STL.",
  num_test_samples: "How many held-out samples the SimulGen-VAE reconstruction picture shows, one row each.",
  preview: "geometry_ingest only: render a preview strip of the first ingested samples beside the output dataset. In mode inspect it is the only output.",
  preview_max_samples: "How many ingested samples the preview strip shows.",
  // HELP is keyed by config key, and several keys are shared across routes with
  // different meanings -- so shared entries name each meaning. The old
  // latent_dim text ("per-level hierarchical latent width") was true only for
  // SimulGen-VAE and shown, unchanged, on the other ten routes.
  latent_dim: "Hidden width. MeshGraphNets family: node/edge latent size; Transolver: token width (must be divisible by num_heads); SDFFlow: channels per latent token; SimulGen-VAE: per-level hierarchical latent width.",
  latent_dim_end: "Main SimulGen latent width.",
  lc_filter: "Space-separated latent-conditioner widths.",
  lc_data_type: "csv: MLP conditioner over an ordered CSV (param_dir); image: CNN conditioner over condition images (param_dir); hdf5: MLP conditioner over the dataset's own cond_var rows, no separate file.",
  param_dir: "CSV file or image directory ordered to match sorted HDF5 sample IDs.",
  field_start_row: "First physical-field row; the checked example leaves rows 0:3 for reference coordinates.",
  num_var: "Number of physical field components supplied to the VAE.",
  node_end: "Optional node slice end; zero means all nodes.",
  timesteps_reduced: "Optional timestep truncation; zero means the full trajectory.",
  loss_type: "1=MSE, 2=MAE, 3=SmoothL1, 4=Huber.",
  skip_completed_stages: "Reuse a complete stage only when its checkpoint metadata is configuration-compatible.",
  resume_training: "Keep <checkpoint>.resume during training; a cut-off run of this same config continues from it to the last epoch. Single-GPU training only.",
  resume_interval_minutes: "Minutes between resume states (written at the next epoch boundary); default 15.",
  parallel_mode: "Backend validator filters valid modes and reports insufficient GPU counts.",
  learningr: "Native flat-config spelling for learning rate.",
  use_checkpointing: "Activation checkpointing trades additional compute for a lower training memory peak.",
  coordinate_normalization: "Coordinate transform recorded with the checkpoint and restored for inference.",
  _ddp_port: "Runtime-injected internal key, visible for completeness but normally not user-authored.",
  _pin_memory: "Runtime-injected internal key, visible for completeness but normally not user-authored.",
  latent_type: "Where the MeshGraphNets-V latent lives (needs use_multiscale for local/hybrid). global (HI-MGN-V): num_z per-graph slots of vae_latent_dim. local (HI-MGNflow): latent_ch channels on every coarsest node. hybrid (HI-MGN-hybrid): both, with one coarse-level flow prior moving them together. Checkpoint architecture.",
  use_deformed_edge: "Whether the edge features follow the displaced geometry (True) or stay on the reference geometry (False). True reads the displacement from the state columns named by displacement_indices.",
  displacement_indices: "Three state-column indices that hold the displacement (ux, uy, uz); -1 pads a missing axis with zero. Used when use_deformed_edge is True.",
  vae_encoder_mp_layers: "Message-passing depth of the MeshGraphNets-V posterior graph encoder.",
  inference_samples: "Number of stochastic field trajectories. Used by MeshGraphNets-V inference.",
  inference_batch_size: "How many stochastic trajectories are evaluated together; lower it to reduce inference memory.",
  infer_chunk_size: "Transolver / AB-UPT inference chunk size (AB-UPT: query nodes per chunk, 0 = 16384). Leave blank to use the checkpoint/model configuration.",
  infer_query_chunk_size: "Neural-operator query decode chunk size. Leave blank for the checkpoint/model default.",
  best_by: "Checkpoint selection metric: reconstruction, CRPS, or deterministic validation error.",
  opt_subspace_dim: "Number of flow-noise design coordinates the optimizer searches. Each one tilts the base noise draw toward its own Gaussian direction; every point stays an exact N(0, I) noise, so fewer coordinates make the search cheaper without leaving the learned distribution.",
  opt_subspace_seed: "Seed that fixes the Gaussian search directions. Keep it fixed when comparing optimization runs.",
  opt_condition_dims: "Comma-separated trained FM condition names that become design variables, such as volume and area.",
  opt_shell_scale: "Default half-width of the latent search box when opt_latent_range is unset. Nothing is clipped: at the default 1.25 with 12 coordinates the box corner turns about 77 degrees away from the base noise draw. (Runs written before the gnomonic noise chart also clipped to this shell radius.)",
  opt_latent_range: "Per-coordinate bound for the latent design coordinates; defaults to opt_shell_scale. |x| = 1 is a 45-degree turn from the base noise draw, so a wider box explores shapes further from it.",
  opt_target_faces: "Target surface-face count used for each search-stage FEA mesh.",
  opt_mesh_size_max: "Maximum gmsh element size, in normalized geometry units, during the search stage.",
  opt_load_cases: "Comma-separated structural load cases evaluated for every candidate: vertical, horizontal, diagonal, or torsion.",
  opt_length_scale: "Metres per normalized geometry unit; required to convert generated shapes into physical FEA dimensions.",
  opt_material_e: "Young's modulus in pascals for the structural solve.",
  opt_material_nu: "Poisson ratio for the structural material model.",
  opt_material_rho: "Material density in kg/m^3, used to compute mass.",
  opt_yield_stress: "Yield stress in pascals used for the stress feasibility constraint.",
  opt_stress_percentile: "Nodal von Mises percentile treated as peak stress; a percentile is more robust than a single-node maximum.",
  opt_baseline_size: "Number of random generated designs analysed before the search. They calibrate the stress and displacement allowables; with opt_budget 0 they are the whole screen, and the lightest one meeting the limits is delivered.",
  opt_screen_batch: "opt_analysis surrogate only: designs predicted per HI-MGN call while the opt_baseline_size population is analysed. Each call pays one model load, so larger chunks are faster; progress is printed after every chunk. 0 = the whole population in one call.",
  opt_noise_mode: "chart (default): CMA-ES searches a chart around one base noise draw. full: each screened design is its own independent noise draw (design i = draw i of pool opt_seed), so pools never overlap; screening only, needs opt_budget 0.",
  opt_decode_stride: "Banded SDF decoding: evaluate the decoder on every n-th grid line, then exactly only in blocks near the surface; far-field values are interpolated. 0 = dense grid (default). 5 at mc_resolution 256 evaluates about a fifth of the grid.",
  opt_decode_band: "Banded decoding margin: a block is decoded exactly when its corners change sign or come within this many block diagonals of the surface. Larger is safer and slower.",
  opt_stress_margin: "Multiplier applied to the baseline peak-stress allowance; values below one are stricter. 0 turns the stress constraint off: only mass and the deflection limit score a design, and peak stress is still reported.",
  opt_disp_margin: "Multiplier applied to the baseline displacement allowance; values below one are stricter. Ignored when opt_vertical_disp_max is set.",
  opt_vertical_disp_max: "Deflection requirement in millimetres: the largest |u_z| allowed under the vertical load case. Mass is minimized subject to it (and the stress allowable); it replaces the population-calibrated displacement allowance. 0 turns it off. Needs vertical in opt_load_cases.",
  opt_stress_weight: "Quadratic objective penalty for exceeding the stress allowance.",
  opt_disp_weight: "Quadratic objective penalty for exceeding the displacement allowance.",
  opt_budget: "Maximum number of generate-mesh-solve evaluations in the CMA-ES search. 0 = screening: no search, the opt_baseline_size designs are generated and analysed once, the lightest one meeting the limits is delivered, and screening.csv lists every screened design.",
  opt_popsize: "CMA-ES population evaluated per generation.",
  opt_sigma0: "Initial CMA-ES step size in normalized design coordinates.",
  opt_seed: "Seed for the baseline population and CMA-ES trajectory.",
  opt_analysis: "Analysis backend for optimize mode. fea runs the exact mesh-and-solve path; surrogate runs the faster HI-MGN approximation and must not be treated as structurally trustworthy until its checkpoint is validated on representative held-out data.",
  opt_surrogate_checkpoint: "HI-MGN checkpoint used only when opt_analysis is surrogate. It must match the model family and feature contract named by opt_surrogate_config.",
  opt_surrogate_config: "HI-MGN inference config used only when opt_analysis is surrogate. It defines the dataset schema, variables, normalization, graph construction, and rollout settings expected by the checkpoint.",
  opt_surrogate_python: "Optional Python interpreter for the nested HI-MGN launch when opt_analysis is surrogate. Leave empty to reuse SDFFlow's own interpreter; set it when SDFFlow and MeshGraphNets live in separate environments (the SDFFlow one lacks torch_geometric).",
  opt_surrogate_target_nodes: "Approximate surface-node count sampled for each surrogate evaluation. Larger values preserve more geometric detail but increase graph construction and inference cost.",
  opt_fea_verify: "Surrogate searches only: after the search, re-solve the optimized design, the best baseline, and the typical baseline with the real tet4 FEA solver at the surrogate's label resolution, and add the solver's mass, stress, |u_z|, and limit verdicts to report.md, summary.json, and the fea_* columns of the optimization table. Costs three meshes and solves. No effect with opt_analysis fea, which already re-solves its winner at opt_verify_*.",
  opt_verify_resolution: "Marching Cubes resolution used to regenerate the final winner for verification.",
  opt_verify_target_faces: "Surface-face target for the final refined verification mesh.",
  opt_verify_mesh_size_max: "Maximum gmsh element size for the final refined verification solve.",

  // --- Shared data contract and training keys -------------------------------
  // These are the rows a user sees on every model block and in every "Required"
  // tab, and none of them had help: the sheet fell back to "Manual input is
  // retained because the live spec does not publish a closed value set".
  cond_var: "Trailing input-only rows after the state rows: conditions the model reads (boundary, flight or process parameters) but never predicts. They get their own normalization and are carried unchanged through a rollout. 0 reproduces the pre-conditioning behaviour.",
  feature_loss_weights: "One weight per output_var channel, comma-separated; scales each channel's share of the loss.",
  positional_features: "Number of positional feature channels appended to every node input (encoded coordinates).",
  infer_timesteps: "Rollout length in steps. For a dataset with T timesteps the paired training config uses T-1: the first frame is the initial condition.",
  time_integration: "ar_ot: one-step, teacher-forced training. ar_rt: full-trajectory autoregressive rollout training, slower per epoch but trained against its own compounding error.",
  split_seed: "Seed of the deterministic train / validation / test split.",
  training_seed: "Seed of the initial weights, batch order and noise. Runs that differ only here share one split, so they are repeats of one experiment.",
  warmup_epochs: "Epochs of linear learning-rate warm-up before the schedule takes over.",
  weight_decay: "Optimizer L2 weight decay.",
  use_amp: "Mixed-precision training: bfloat16 where the GPU supports it, else float16.",
  use_ema: "Keep an exponential moving average of the weights and validate and checkpoint with it.",
  ema_decay: "EMA decay per step. 0.99 to 0.999 is typical; higher is smoother and slower to follow.",
  val_interval: "Run validation every N epochs.",
  num_workers: "DataLoader worker processes. The mesh loaders here are input-bound, so more than 2 to 4 rarely helps.",
  grad_accum_steps: "Micro-batches accumulated before each optimizer step; the effective batch is batch_size times this.",

  // --- MeshGraphNets family -------------------------------------------------
  edge_var: "Edge feature count. Fixed at 8 for the MeshGraphNets family (mesh- and world-space relative position plus their norms); MGN-EDGE-001 rejects any other value.",
  use_multiscale: "True builds the HI-MGN V-cycle hierarchy and makes coarsening_type, multiscale_levels, voronoi_clusters and mp_per_level mandatory. False runs the flat stack sized by message_passing_num.",
  message_passing_num: "Message-passing blocks in the flat model. Ignored when use_multiscale is True; mp_per_level sizes each level instead.",
  coarsening_type: "How each coarser level is built: bfs, voronoi_centroid, voronoi_inherit or voronoi_seedmean (what every checked-in HI-MGN config uses). The bare 'voronoi' alias was removed and the native build raises on it.",
  multiscale_levels: "Number of coarser levels below the fine mesh. mp_per_level then needs 2 x levels + 1 entries; voronoi_clusters one value or one per level.",
  voronoi_clusters: "Target node count per coarse level, e.g. 500, 100 for two levels on a 3131-node mesh. A single value is reused for every level.",
  mp_per_level: "Message-passing blocks per V-cycle stage, listed pre-levels, coarsest, post-levels: 3, 4, 6, 4, 3 for two levels.",
  hierarchy_variants: "How many independently seeded coarsening partitions to cache per sample; training rotates through them per epoch as augmentation. 1 disables that.",
  hierarchy_seed: "Seed of the coarsening partition. Pinning it makes inference rebuild the hierarchy the model trained on; unseeded, about half the partition differs between runs.",
  hierarchy_cache_keep: "Keep the on-disk hierarchy cache (dataset/<name>.mscache.*) after the run instead of deleting it.",
  vae_latent_dim: "MeshGraphNets-V: width of the per-graph stochastic latent sampled at every rollout step.",

  // --- Transolver -----------------------------------------------------------
  num_layers: "Transolver: blocks. AB-UPT: blocks after the geometry block.",
  num_heads: "Attention heads. latent_dim must be divisible by it (TRANS-HEADS-001, ABUPT-HEADS-001); AB-UPT also needs latent_dim / num_heads >= 6 for the 3D RoPE.",
  slice_num: "Physics-Attention slices per head. Attention memory scales with heads x nodes x slice_num per layer, so this, not latent_dim, drives VRAM.",
  attention_kernel: "naive materializes the full attention; slice_space streams it and is required by chunk_size, amortized_training and node_shard.",

  // --- AB-UPT (methods/AB_UPT/README.md) --------------------------------------
  anchor_nodes: "AB-UPT: anchors per training sample (random nodes; they attend to each other). One number, or surface, volume with two branches. 0 or at least the node count = every node. UCAE stage 2: anchors of the ab_upt processor.",
  query_nodes: "AB-UPT: further random nodes per training sample that only read from the anchors (0 = none). Must be 0 under ar_rt.",
  anchor_infer_nodes: "AB-UPT: anchors at inference (0 = every node). Every node is predicted; queries run in chunks of infer_chunk_size.",
  geometry_supernodes: "AB-UPT: supernodes of the geometry encoder (pooled from their neighbours, then self-attention); every block of the first layer cross-attends to them. 0 turns the encoder off.",
  geometry_neighbors: "AB-UPT: neighbours pooled into each supernode.",
  geometry_radius: "AB-UPT: neighbourhood radius in model coordinates (after coordinate_normalization x coordinate_scale); a point at exactly the radius is outside. 0 = the plain k nearest.",
  geometry_neighbor_selection: "AB-UPT: which geometry_neighbors points inside geometry_radius each supernode pools: nearest, or index (the first ones in point order, as the official code's CUDA radius search; needs geometry_radius > 0).",
  geometry_blocks: "AB-UPT: self-attention blocks over the supernodes.",
  surface_node_types: "AB-UPT: node-type values whose nodes form the surface branch (the rest is the volume branch). Unset = one branch. Needs use_node_types True.",
  cross_branch_blocks: "AB-UPT: (self-attention, cross-branch attention) pairs after the geometry block; needs two branches.",
  branch_specific_blocks: "AB-UPT: last self-attention blocks whose weights are NOT shared between the two branches.",
  coordinate_scale: "AB-UPT: factor on the normalized coordinates (the paper scales positions to [0, 1000]).",
  decoder_norm: "AB-UPT: LayerNorm before each linear output head. Off by default: the paper's and the official heads are linear only.",
  small_output_init: "AB-UPT: start the output heads with small weights (default on for T > 1, so a rollout starts near the identity).",
  optimizer: "AB-UPT: adamw, or lion (the paper's optimizer; use a smaller learningr, the paper used 0.00005).",
  min_learningr: "AB-UPT: floor of the cosine learning-rate schedule.",

  // --- MLP -------------------------------------------------------------------
  hidden_layers: "Comma-separated hidden layer widths, e.g. 256,256,128.",
  activation: "Hidden-layer activation.",

  // --- Neural operators -----------------------------------------------------
  fno_grid_resolution: "Latent grid size per spatial axis: 2 or 3 entries matching the data's dimensionality (ex9 is 2-D: 64, 32). Mesh values are interpolated onto this grid.",
  fno_modes: "Retained Fourier modes per axis, same entry count as fno_grid_resolution. Each must be at most grid/2 (last axis grid/2 + 1).",
  fno_hidden_channels: "Channel width of the spectral layers.",
  fno_layers: "Number of spectral convolution layers.",
  deeponet_sensor_resolution: "Fixed sensor grid per axis at which the branch net samples the input field (2 or 3 entries).",
  deeponet_hidden_channels: "Width of the branch and trunk MLPs.",
  deeponet_branch_depth: "Branch-net layers.",
  deeponet_trunk_depth: "Trunk-net layers.",
  deeponet_basis_dim: "Number of basis functions the branch and trunk outputs are contracted over (the DeepONet p).",
  point_sensor_count: "Points sampled per sample as the branch input; point_resample_each_epoch redraws them every epoch.",
  point_hidden_channels: "Width of the point encoder and trunk MLPs.",
  point_feature_dim: "Pooled per-sample feature width produced by the PointNet branch.",
  pointnet_depth: "PointNet layers before pooling.",
  point_trunk_depth: "Trunk layers evaluated at each query point.",

  // --- SimulGen-VAE -----------------------------------------------------------
  output_dir: "Directory for periodic reconstruction / generation test artifacts and for reconstruct- and sample-mode outputs.",
  node_start: "Optional node-axis slice start (0 = first node); pairs with node_end.",
  network_size: "small or large: preset width of the VAE encoder / decoder blocks.",
  alpha: "SimulGen-VAE: reconstruction-loss weight relative to the KL term (1e6 in the checked configs). SDFFlow interpolate: position in [0, 1] between the two endpoints -- of the FM source noise under interpolation_space slerp_noise (the default, so the result is an on-manifold sample and its latent distances to the endpoints are not symmetric), of the normalized latents under lerp_latent.",
  init_beta_divisor: "Initial KL weight is 10^-divisor; it warms up to beta_target over kl_warmup_epochs.",
  vae_training_epochs: "Epochs for the VAE stage of the merged pipeline. The standalone train_vae mode uses training_epochs instead.",
  vae_learningr: "Learning rate for the VAE stage.",
  lc_dropout: "Dropout in the latent conditioner.",
  use_spatial_attention: "1 enables spatial attention in the image (CNN) conditioner; inert for csv and hdf5 conditions.",
  lc_training_epochs: "Epochs for the latent-conditioner stage of the merged pipeline. The standalone train_lc mode uses training_epochs.",
  lc_batch_size: "Batch size for the latent-conditioner stage.",
  lc_learningr: "Learning rate for the latent-conditioner stage.",

  // --- SDFFlow ---------------------------------------------------------------
  latent_tokens: "Latent tokens per shape. 1 is a single global code (DeepSDF-style, pairs with decoder_type mlp); more than 1 pairs with decoder_type attention (VecSet-style).",
  use_conditions: "Condition the flow-matching stage on the shape descriptors in condition_names. Off, the generator is unconditional and cond_values are ignored.",
  cond_dropout: "Fraction of FM batches trained with the null condition. Required when use_conditions is True, and what makes classifier-free guidance (cfg_scale) possible.",
  condition_names: "Subset and order of the dataset's cond_names attribute used as FM conditions. cond_values at sample time follow this order.",
  num_encoder_points: "Surface points (with normals) drawn per shape, per epoch, for the VAE encoder. Keep it BELOW the number the dataset stores: set equal to it, the without-replacement draw is just a permutation of one fixed point set, and because the encoder is permutation-invariant the shape then presents a bit-identical input every epoch -- which removes the only surface augmentation. The v3 recipe draws 6144 of the 8192 stored.",
  num_query_points: "SDF query points per shape used to supervise the decoder.",
  decoder_type: "mlp: DeepSDF-style coordinate MLP. attention: VecSet-style cross-attention over the latent tokens.",
  decoder_hidden: "Decoder hidden width (mlp) or attention d_model.",
  decoder_layers: "MLP layers (mlp) or cross-attention blocks (attention).",
  encoder_dim: "Point-cloud cross-attention encoder d_model.",
  encoder_heads: "Encoder cross-attention heads.",
  encoder_blocks: "Encoder cross-attention blocks.",
  fm_hidden: "Velocity-network hidden width.",
  fm_blocks: "AdaLN-Zero residual blocks in the velocity network.",
  fm_cond_hidden: "Timestep and condition embedding width.",
  fm_latent_draws: "Codes cached per TRAINING shape for the flow-matching stage (default 1 = the encoder mean). K > 1 encodes each shape K times, each from a different fixed surface subsample plus the VAE's own posterior noise, so the velocity net sees a small cloud around every shape instead of one point to memorize; validation keeps the mean. An epoch then runs K x the steps, so lower the FM epochs to match (the K=8 recipe halves them).",
  fm_training_epochs: "Epochs for the flow-matching stage of the merged pipeline. The standalone train_fm mode uses training_epochs.",
  fm_batch_size: "Latents per step in the flow-matching stage.",
  fm_learningr: "Learning rate for the flow-matching stage.",
  num_samples: "SDFFlow: shapes to generate in sample mode. SAR / LDGN: field samples drawn per held-out geometry in mode inference (route default 64; ex3 uses 64 = its draws per geometry).",
  seed: "Seed for the latent noise, and for the CMA-ES trajectory in optimize mode. In the training modes it is the run seed: each rank seeds torch/numpy/python and its train DataLoader shuffle with seed + rank, while model construction is put back on the rank-independent base seed. Leave it out for the legacy unseeded run -- but then two runs of the same config differ, and a sweep has no noise floor to judge its arms against.",
  ode_steps: "Integration steps for flow-matching sampling. A sampling-time cost, not architecture: the same checkpoint runs at any step count.",
  mc_resolution: "Marching-cubes grid resolution for the output surface; cost grows with the cube of this.",
  input_mesh: "Mesh file to encode and reconstruct in reconstruct mode.",
  source_num_samples: "Number of latents drawn before sample_index_a and sample_index_b pick the two to interpolate.",
  sample_index_a: "Index of the first drawn sample to interpolate from.",
  sample_index_b: "Index of the second drawn sample to interpolate to.",

  // --- Geometry ingest -------------------------------------------------------
  input_geometry: "A single CAD/mesh file, or a directory that is walked recursively for meshes. Resolved relative to the method repository like every other path key.",
  output_dataset: "Destination HDF5 written by `ingest`. `inspect` is a dry run and writes nothing, so this key is only emitted for `ingest`.",
  reader: "auto picks gmsh for CAD (STEP/IGES/BREP) and trimesh for meshes (STL/OBJ/PLY). trimesh cannot read CAD at all; gmsh can do both but is slower.",
  mesh_type: "surface keeps the boundary triangles; volume asks gmsh for a tetrahedral mesh, which only works for watertight solids.",
  emit: "Which contract to write: graph (nodes + mesh_edge, for MeshGraphNets) or pointcloud (sampled points, for the operators and Transolver). Both can be written at once.",
  num_fields: "How many zero-filled field rows to allocate after the coordinates, so the file matches the shared dataset contract a model expects.",
  num_points: "Points sampled per shape for the point-cloud output. Ignored when emit is graph only.",
  resample_method: "fps spreads points evenly by farthest-point sampling; random is cheaper and clumpier.",
  mesh_size_min: "gmsh minimum element size, in the geometry's own units. 0 leaves gmsh's default.",
  mesh_size_max: "gmsh maximum element size, in the geometry's own units. This is the main control over mesh density; 0 leaves gmsh's default.",
  limit: "Process at most this many input files. 0 means all of them.",

  // --- SDFFlow v3 encoder / split / evaluate ---------------------------------
  encoder_query_type: "learned uses trained query vectors; fps uses farthest-point-sampled input points as the queries. fps makes the latent token ORDER depend on the input point set, so pair it with decoder_type attention -- the flattened-token mlp decoder would see an input-dependent channel layout (SDF-QUERY-002).",
  posterior_min_std_rel: "Floor on the posterior standard deviation, relative to the latent scale. 0 disables the floor.",
  vae_best_modelpath: "Where the best-validation VAE checkpoint is written, alongside the last-epoch vae_modelpath.",
  fm_best_modelpath: "Where the best-validation FM checkpoint is written, alongside the last-epoch fm_modelpath. Same complete payload (the frozen VAE is embedded), so it is a stand-alone inference artifact. Safe to select on, unlike the VAE: the FM is the terminal stage, and its validation loss is the same quantity at every epoch because the FM objective has no warmup ramp (fm_warmup_epochs is learning-rate only).",
  split_by_parent: "Keep every shape derived from one parent geometry on the same side of the train/val/test split. Off, near-duplicate variants of the same part land on both sides and the held-out score is optimistic.",
  eval_split: "Which split to score: train, val, or test. Use val for model selection and touch test once, for the final winner.",
  eval_num_shapes: "How many shapes of the split to score. 0 scores all of them; N scores a random subset of that size, drawn with eval_seed -- not the first N, because under split_by_parent the split is ordered parent by parent and a head slice would be one or two part families.",
  eval_seed: "Seed for the deterministic encoder subsample drawn from each shape.",
  latent_refine_steps: "Adam steps that optimize the latent against the shape's stored SDF labels with the decoder frozen. 0 reports the encoder mean only; above 0 the stored query points are halved -- refinement fits one half and BOTH the encoder (enc_*) and refined (ref_*) metrics are scored on the other -- so the gap separates encoder error from decoder capacity without measuring fit. Expect near-zero movement on an undertrained checkpoint, whose decoder is barely z-sensitive.",
  latent_refine_lr: "Adam learning rate for that latent refinement.",
  latent_refine_prior_weight: "Weight on ||z - z_encoder||^2 during refinement -- summed over the latent scalars and averaged over the batch, so it keeps its meaning as the latent grows. Keeps the refined latent near the encoder's estimate; calibrate against latent_shift_l2 in the per-shape rows. 0 lets the latent drift freely.",
  interpolation_space: "slerp_noise interpolates the FM source noise spherically, so the endpoints reproduce the original samples. With cond_values, every slerp row is integrated under that ONE condition request, so the endpoints are the conditional samples mode sample would draw -- pick two indices of the same class. lerp_latent is the legacy straight line in normalized latent space and refuses cond_values. cond_sweep keeps ONE noise row (sample_index_a) fixed and integrates it under sweep_steps conditions lerped from cond_values_a to cond_values_b -- the controllable morph a designer asks for (lighter, stiffer, ...), scored per panel by the geometric audit.",

  // --- SDFFlow conditional generation ---------------------------------------
  cond_dropout_mode: "all (legacy): one Bernoulli mask per sample and a learned null embedding -- every condition must be given at inference. per_dim: an independent mask per condition entry with a learned null value and the mask fed to the network, so a sample request may leave entries 'nan' (unspecified) and the model fills them in from the ones given. Stored in the FM checkpoint; the two modes do not share parameters.",
  cond_values_a: "Condition vector at the START of a cond_sweep, in the FM checkpoint's cond_names order and stored space (natural log for log_* FEA names). 'nan' = unspecified (per_dim checkpoints only).",
  cond_values_b: "Condition vector at the END of a cond_sweep; same order and length as cond_values_a. The sweep is a straight line between the two in normalized condition space.",
  interpolation_steps: "slerp_noise / lerp_latent only: render a strip of alphas linspace(0, 1, interpolation_steps) instead of the three-panel (0, alpha, 1) figure; alpha is then not read. Must be >= 3 (both endpoints are always included). Files are sample_<seed>_<a>_<b>_step<k>.stl plus one strip PNG. Leave empty for the three-panel figure.",
  sweep_steps: "Panels in a cond_sweep: alphas linspace(0, 1, sweep_steps); each is integrated from the same noise row and written as sample_<seed>_sweep_<k>.stl plus one strip PNG. Fewer than 2 shows no morph.",
  guidance_enabled: "C2: calibrated endpoint-prediction guidance during the FM ODE. After each Euler step the one-step endpoint x1_hat is decoded through the soft SDF proxy and the latent is nudged toward the requested volume/area (in calibrated proxy units). Needs descriptor_calibration_path and a conditional request (cond_values). Off by default; measured on the ex1 pilot only.",
  guidance_t_start: "Guidance acts on Euler states with t_start <= t < 1; the endpoint estimate is unreliable at small t, so the early trajectory is left alone. Pilot value 0.3.",
  guidance_eta: "Guidance strength (> 0). The per-sample RMS-normalized gradient is scaled by eta * (1 - t). Pilot value 0.1.",
  guidance_step_mode: "velocity_dt: the correction is a velocity integrated over dt, so the total strength does not change with ode_steps (equals the pilot at 50 steps). per_step_jump: the pilot's per-step state jump, whose total grows with ode_steps -- only for reproducing the 50-step pilot.",
  guidance_targets: "Which requested conditions guidance / Newton act on. Only volume and area have a soft SDF proxy; other names are ignored with a note, and FEA-named conditions are measured by condition_audit instead.",
  soft_descriptor_resolution: "Cell-centre grid resolution of the differentiable soft volume/area proxy (48 in the pilot). Must match the value the calibration was fitted with -- the calibration file refuses a mismatch.",
  soft_descriptor_tau: "Sigmoid temperature of the soft occupancy, in normalized SDF units (0.032 in the pilot). Must match the calibration.",
  descriptor_calibration_path: "The affine calibration proxy = a * true + b of the soft proxy against the real Marching Cubes measurement, fitted per descriptor on the val split by evaluate + eval_task descriptor_calibration. Bound to the exact VAE/FM pair and proxy settings (SHA-256 checked). Read by sample guidance/Newton and by eval_task conditional; written by the calibration task.",
  newton_rounds: "E2: rounds of proxy-Jacobian Newton correction applied to each retained latent after sampling. Each round measures the decoded mesh, takes a damped least-squares step toward the requested volume/area, and keeps it only if the TRUE relative residual drops. 0 = off. Pilot: 3 rounds, volume median error 7.6% -> 0.28%.",
  newton_step_cap_rms: "Cap on one Newton step, as coordinate RMS in the normalized flat latent (cap = value * sqrt(latent_flat_dim)). 0.12 in the pilot; the uncapped step collapsed shapes.",
  newton_line_search_tries: "Backtracking tries per round: dz, dz/2, dz/4 for 3. A step is accepted only if the decoded mesh is valid and the true residual norm decreases.",
  newton_measure_resolution: "Marching Cubes resolution of the true measurement inside the Newton loop. Defaults to mc_resolution, and that is what it should stay: the calibration slope is fitted against the export path at mc_resolution and the audit reports there, so a different grid makes E2 converge a residual it is not scored on (MC volume moves ~0.05-0.1% between res 96 and 128). DescriptorCalibration.check_compatible refuses a mismatched artifact.",
  condition_audit: "How decoded meshes are re-measured against the request. geometric: volume/area/bbox from the mesh (always runs). fea: also gmsh-mesh and solve the GE load cases with design_loop (needs gmsh + pyamg). surrogate: design_loop's HI-MGN surrogate (needs opt_surrogate_config / opt_surrogate_checkpoint). fea/surrogate fall back to geometric with one printed message when unavailable; the metadata records which backend ran. Both are relative-only: tet4 is stiff and the solver reports a stress percentile.",
  eval_task: "reconstruction: held-out VAE reconstruction metrics (default). descriptor_calibration: fit and write descriptor_calibration_path from calibration_num_shapes x calibration_samples_per_shape samples of the split's conditions. conditional: paired-noise condition-accuracy benchmark of eval_methods against the split's true conditions (needs fm_modelpath).",
  eval_methods: "Comma list for eval_task conditional, subset of plain, rejection, c2, e2, c2e2. All methods start from the same seeded noise per shape; rejection uses candidate_multiplier, c2 the guidance_* keys, e2 the newton_* keys (both need descriptor_calibration_path).",
  calibration_num_shapes: "Shapes of eval_split whose true conditions seed the calibration samples (eval_task descriptor_calibration).",
  calibration_samples_per_shape: "Samples generated per calibration shape; the affine fit sees calibration_num_shapes x this many (proxy, true) pairs per descriptor.",
  cond_dropout_all_prob: "per_dim only: probability that a training row has EVERY condition masked, i.e. how often the classifier-free-guidance unconditional branch is trained. Independent per-entry dropout alone would draw that row with probability cond_dropout ** cond_dim (6e-5 for six conditions at 0.2), leaving the CFG branch near initialization. 0 restores the chance-only behaviour, and cfg_scale must then stay 1.0.",
  calibration_min_r2: "eval_task descriptor_calibration: refuse to save a calibration whose per-descriptor fit is weaker than this (0 disables). C2/E2 apply proxy_target = a * true + b, so a poorly determined slope makes the correction worse rather than weaker -- the pilot's uncalibrated round 1 took volume error from 7.6% to 23%.",
  eval_exclude_shapes: "Comma list of HDF5 shape indices to drop from the evaluate pool before the seeded subset is drawn. DeepJEB index 2099 (131_561) is a partial STL carrying full-bracket labels: no generator can hit its conditions, and at n=32 one such shape dominates the p95 column of every method."

};

export const INPUT_SOURCE_META = {
  "source.cad": {
    key: "path",
    kind: "geometry",
    label: "CAD / mesh input",
    // Mirrors _MESH_GLOBS in studio_backend/paths.py exactly: .msh was offered
    // and cannot be read, .brep is read and was not offered.
    accept: ".stl,.ply,.obj,.off,.step,.stp,.igs,.iges,.brep"
  },
  "source.hdf5": {
    key: "path",
    kind: "dataset",
    label: "HDF5 input",
    accept: ".h5,.hdf5"
  },
  "source.parameters": {
    key: "binding",
    kind: "dataset",
    label: "Parameter input",
    accept: ".csv,.json"
  },
  "source.checkpoint": {
    key: "path",
    kind: "checkpoint",
    label: "Saved model input",
    accept: ".pth,.pt,.ckpt"
  }
};

/* Manual zoom stops at 45%: below that a node's text is unreadable, so stepping
   there with +/- is never what someone wants. "Fit graph" is the exception --
   it is a request to see the whole pipeline, and refusing to zoom out is how it
   used to leave blocks stranded under the toolbar. Saved views are clamped to
   the fit range so a fitted workspace reloads exactly as it was left. */
export const MIN_ZOOM = .45;
export const FIT_MIN_ZOOM = .22;
export const MAX_ZOOM = 1.6;

export const NODE_WIDTH = 272;
export const NODE_HEADER_HEIGHT = 58;
export const NODE_PREVIEW_HEIGHT = 105;
export const PORT_START_Y = 183;
export const PORT_GAP = 30;
export const NODE_FOOTER_HEIGHT = 78;
