export type JobState = 'queued' | 'running' | 'cancelling' | 'succeeded' | 'failed' | 'canceled';

export interface Asset {
  id: string;
  name: string;
  extension: string;
  media_type: 'image' | '3d';
  source: 'uploaded' | 'generated';
  width: number;
  height: number;
  size_bytes: number;
  created: number;
  renamed?: boolean;
  url: string;
  thumbnail: string;
  spz_url?: string;
}

export interface LibraryPage {
  items: Asset[];
  total: number;
  page: number;
  pages: number;
}

export interface MaskStroke {
  points: [number, number][];
  size: number;
  erase: boolean;
}

export type SubjectPoint = [number, number] | [number, number, 0 | 1];

export interface SubjectSelection {
  width: number;
  height: number;
  mode: 'smart' | 'manual';
  box?: [number, number, number, number] | null;
  points: SubjectPoint[];
  strokes: MaskStroke[];
  feather: number;
}

export interface FlitoCapabilities {
  ready: boolean;
  message?: string | null;
  model: string;
  revision: string;
  checkpoint?: string;
  backend: string;
  precision: string;
  compute: string;
  input_resolution: number;
  qualities?: ('fast' | 'quality')[];
  default_quality?: 'fast' | 'quality';
  default_steps: number;
  supported_steps: number[];
  default_teacher_steps?: number;
  default_cfg_scale?: number;
  default_remove_bg: boolean;
  default_crop: boolean;
  default_fill_ratio: number;
  output_formats: string[];
}

export interface Residency {
  state: 'unloaded' | 'loading' | 'resident' | 'running' | 'unloading';
  pid?: number | null;
  idle_seconds: number;
  expires_at?: number | null;
  memory?: Record<string, number>;
  reason?: string;
}

export interface FlitoJob {
  id: string;
  kind: 'image_to_3d';
  state: JobState;
  stage: string;
  input_id: string | null;
  output_id: string | null;
  error?: string | null;
  created: number;
  started?: number | null;
  finished?: number | null;
  progress: {
    phase?: string;
    kind?: string;
    current?: number;
    total?: number;
  };
  params: {
    label: string;
    quality?: 'fast' | 'quality';
    remove_bg: boolean;
    crop: boolean;
    fill_ratio: number;
    steps: number;
    cfg_scale?: number;
    seed: number;
    source_width: number;
    source_height: number;
    subject_selection?: SubjectSelection | null;
    model: string;
    precision?: string;
    compute?: string;
  };
  metrics: {
    flito?: {
      num_voxels?: number;
      num_gaussians?: number;
      ply_bytes?: number;
      spz_bytes?: number;
      elapsed_s?: number;
      conditioning_cached?: boolean;
      bg_removed?: boolean;
      quality?: 'fast' | 'quality';
      steps?: number;
      cfg_scale?: number;
      seed?: number;
      device?: string;
      arch?: string;
      runtime?: string;
      stages?: Record<string, number>;
    };
  };
}

export interface Snapshot {
  flito_jobs: FlitoJob[];
  assets: Record<string, Asset>;
  flito_capabilities: FlitoCapabilities;
  flito_library_revision: number;
  residency: Residency;
  server_time: number;
}

export const isPending = (job: {state: JobState}) => ['queued', 'running', 'cancelling'].includes(job.state);
export const dimensions = (asset?: Asset | null) => (asset ? `${asset.width} × ${asset.height}` : '');
export const assetTitle = (asset: Asset) => asset.name.replace(/\.(png|jpe?g|webp|svg|ply|spz)$/i, '');
export const assetFilename = (asset: Asset) =>
  /\.(png|jpe?g|webp|svg|ply|spz)$/i.test(asset.name) ? asset.name : `${asset.name}.${asset.extension}`;
export const duration = (seconds: number) =>
  seconds < 60 ? `${Math.floor(seconds)} 秒` : `${Math.floor(seconds / 60)} 分 ${Math.floor(seconds % 60)} 秒`;
