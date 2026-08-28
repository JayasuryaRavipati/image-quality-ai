const FEATURE_LABELS: Record<string, string> = {
  laplacian_var: 'Laplacian variance', laplacian_var_log: 'Laplacian variance (log)', lap_tile_max_log: 'Sharpest tile (log)',
  lap_tile_p90_log: 'Tile sharpness p90 (log)', lap_tile_median_log: 'Median tile sharpness (log)', tenengrad_log: 'Tenengrad (log)',
  grad_mean: 'Mean gradient', grad_p95: 'Gradient p95', fft_hf_ratio: 'High-frequency ratio', reblur_ratio: 'Re-blur ratio',
  edge_density: 'Edge density', brightness_mean: 'Mean brightness', brightness_median: 'Median brightness', brightness_p1: 'Brightness p1',
  brightness_p5: 'Brightness p5', brightness_p95: 'Brightness p95', brightness_p99: 'Brightness p99', clip_low_frac: 'Shadow clipping',
  clip_high_frac: 'Highlight clipping', dark_frac: 'Dark pixels', bright_frac: 'Bright pixels', dark_tile_frac: 'Dark tiles',
  bright_tile_frac: 'Bright tiles', hist_entropy: 'Histogram entropy', hist_peak_frac: 'Histogram peak', unique_levels_frac: 'Grey levels used',
  rms_contrast: 'RMS contrast', dynamic_range: 'Dynamic range', michelson_contrast: 'Michelson contrast', local_contrast_mean: 'Local contrast',
  local_contrast_p90: 'Local contrast p90', noise_sigma_immerkaer: 'Noise σ (Immerkær)', residual_std: 'Residual std', residual_std_flat: 'Noise in flat areas',
  residual_mad_flat: 'Robust noise (flat)', noise_to_signal: 'Noise-to-signal', chroma_noise_std: 'Chroma noise', impulse_frac: 'Impulse pixels',
  residual_tile_ratio: 'Local noise spread', saturation_mean: 'Mean saturation', saturation_std: 'Saturation std', colorfulness: 'Colourfulness',
  lab_a_mean: 'Lab a* mean', lab_b_mean: 'Lab b* mean', channel_spread: 'Channel spread', blockiness: 'Blockiness', flat_block_frac: 'Flat blocks',
  largest_flat_region_frac: 'Largest flat region', constant_row_frac: 'Constant rows', constant_col_frac: 'Constant columns', row_jump_frac: 'Row jumps',
  col_jump_frac: 'Column jumps', row_jump_max: 'Max row jump', col_jump_max: 'Max column jump', zero_frac: 'Pure black pixels', tile_anomaly_max: 'Tile anomaly',
  flat_rect_count: 'Flat rectangles', flat_rect_area_frac: 'Flat rectangle area', extreme_blob_count: 'Black/white blobs', extreme_blob_area_frac: 'Black/white blob area',
  extreme_line_count: 'Black/white lines', thin_line_count: 'Thin lines', thin_line_longest_frac: 'Longest thin line', thin_line_total_frac: 'Thin line length',
  blob_anomaly_max: 'Blob anomaly', blob_anomaly_area_frac: 'Blob anomaly area', outlier_pixel_frac: 'Outlier pixels', spot_count: 'Spots',
  spot_area_frac: 'Spot area', line_segment_count: 'Line segments', line_pixel_frac: 'Line pixels', largest_outlier_blob_frac: 'Largest outlier blob',
  aspect_ratio: 'Aspect ratio', analysis_pixels_log: 'Analysed pixels (log)',
}

export function featureLabel(name: string): string {
  return FEATURE_LABELS[name] ?? name.replace(/_/g, ' ')
}
