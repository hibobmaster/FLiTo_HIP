import {
  AlertCircle, ArrowDownToLine, Box, ChevronLeft, ChevronRight, Crosshair, EllipsisVertical,
  Image as ImageIcon, Images, LoaderCircle, Pencil, Sparkles, Trash2, Upload, X,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import {
  deleteAsset, getFlitoAssetContext, getFlitoLibrary, renameAsset, submitFlitoJob, uploadImage,
} from '../api';
import {
  assetFilename, assetTitle, dimensions, duration, isPending,
  type Asset, type FlitoJob, type Snapshot, type SubjectSelection,
} from '../types';
import { BrandMark } from './BrandMark';
import { ConfirmDialog, RenameDialog } from './Dialogs';
import { GaussianViewer } from './GaussianViewer';
import { ImagePickerModal } from './ImagePickerModal';
import { SubjectSelectorModal } from './SubjectSelectorModal';

interface Props {
  state: Snapshot;
  connected: boolean;
  selected: string | null;
  onSelect: (id: string | null) => void;
  previewAsset: Asset | null;
  onPreviewAsset: (asset: Asset | null) => void;
  sourceAsset: Asset | null;
  onSourceAsset: (asset: Asset | null) => void;
  onCancel: (id: string) => Promise<void>;
  refresh: () => void;
  onError: (message: string) => void;
}

const formatBytes = (bytes?: number) => {
  if (!bytes) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

const FAST_STEP_OPTIONS = [
  {value: 1, label: '1 步', hint: '推荐 · MeanFlow 极速原型'},
  {value: 2, label: '2 步', hint: '微调细节'},
  {value: 4, label: '4 步', hint: '多步精细'},
] as const;

const TEACHER_STEP_OPTIONS = [
  {value: 15, label: '15 步', hint: '均衡速度与精雕质量'},
  {value: 25, label: '25 步', hint: '推荐 · 官方 Teacher FM Heun 质量'},
  {value: 35, label: '35 步', hint: '极致精雕（耗时略长）'},
] as const;

export function FlitoWorkspace({
  state, connected, selected, onSelect, previewAsset, onPreviewAsset: setPreviewAsset,
  sourceAsset, onSourceAsset, onCancel, refresh, onError,
}: Props) {
  const caps = state.flito_capabilities;
  const [quality, setQuality] = useState<'fast' | 'quality'>(caps?.default_quality ?? 'fast');
  const [removeBg, setRemoveBg] = useState(caps?.default_remove_bg ?? true);
  const [crop, setCrop] = useState(caps?.default_crop ?? true);
  const [fillRatio, setFillRatio] = useState(caps?.default_fill_ratio ?? 0.8);
  const [fastSteps, setFastSteps] = useState(caps?.default_steps ?? 1);
  const [teacherSteps, setTeacherSteps] = useState(caps?.default_teacher_steps ?? 25);
  const [cfgScale, setCfgScale] = useState(caps?.default_cfg_scale ?? 3.0);
  const [seed, setSeed] = useState('');
  const [label, setLabel] = useState('');
  const [backdrop, setBackdrop] = useState<'studio' | 'dark' | 'light'>('studio');

  const [pickerOpen, setPickerOpen] = useState(false);
  const [subjectOpen, setSubjectOpen] = useState(false);
  const [subjectSelection, setSubjectSelection] = useState<SubjectSelection | null>(null);
  const [subjectPreviewUrl, setSubjectPreviewUrl] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [canceling, setCanceling] = useState(false);

  const [assets, setAssets] = useState<Asset[]>([]);
  const [page, setPage] = useState(1);
  const [libraryTotal, setLibraryTotal] = useState(0);
  const [revision, setRevision] = useState(0);
  const [remoteContext, setRemoteContext] = useState<{assetId: string; job: FlitoJob | null; input_asset: Asset | null} | null>(null);
  const [managing, setManaging] = useState<{kind: 'rename' | 'delete'; asset: Asset} | null>(null);
  const [manageBusy, setManageBusy] = useState(false);
  const [manageError, setManageError] = useState('');
  const [menu, setMenu] = useState<{asset: Asset; top: number; left: number} | null>(null);

  const fileInput = useRef<HTMLInputElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const flitoJobs = state.flito_jobs || [];
  const selectedJob = flitoJobs.find(job => job.id === selected);
  const doneKey = flitoJobs.filter(job => job.state === 'succeeded').map(job => job.output_id).join(',');
  const libraryRevision = state.flito_library_revision ?? 0;

  useEffect(() => {
    const controller = new AbortController();
    getFlitoLibrary(page, controller.signal).then(data => {
      if (data.pages > 0 && page > data.pages) {
        setPage(data.pages);
        return;
      }
      const nextAssets = data.items.filter(item => item.media_type === '3d');
      setAssets(nextAssets);
      setLibraryTotal(data.total);
      if (previewAsset && !selectedJob) {
        const current = nextAssets.find(item => item.id === previewAsset.id);
        if (current) {
          if (current.name !== previewAsset.name || current.url !== previewAsset.url) setPreviewAsset(current);
        } else {
          getFlitoAssetContext(previewAsset.id, controller.signal).then(ctx => {
            if (controller.signal.aborted) return;
            if (ctx === null) {
              setPreviewAsset(null);
              setRemoteContext(prev => (prev?.assetId === previewAsset.id ? null : prev));
            } else if (ctx.asset.name !== previewAsset.name || ctx.asset.url !== previewAsset.url) {
              setPreviewAsset(ctx.asset);
            }
          }).catch(() => {});
        }
      }
    }).catch(error => {
      if (!controller.signal.aborted) onError(error instanceof Error ? error.message : '无法读取 3D 作品列表。');
    });
    return () => controller.abort();
  }, [revision, libraryRevision, doneKey, onError, page, previewAsset?.id, Boolean(selectedJob)]);

  useEffect(() => {
    if (!menu) return;
    const close = (event: MouseEvent) => {
      if (!menuRef.current?.contains(event.target as Node)) setMenu(null);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setMenu(null);
    };
    document.addEventListener('mousedown', close);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', close);
      document.removeEventListener('keydown', onKey);
    };
  }, [menu]);

  useEffect(() => {
    setSubjectSelection(null);
    setSubjectPreviewUrl(prev => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
  }, [sourceAsset?.id]);

  useEffect(() => {
    return () => {
      if (subjectPreviewUrl) URL.revokeObjectURL(subjectPreviewUrl);
    };
  }, [subjectPreviewUrl]);

  const resultAsset = selectedJob?.output_id ? state.assets[selectedJob.output_id] : undefined;
  const visible3d = selectedJob ? (resultAsset?.media_type === '3d' ? resultAsset : undefined) : previewAsset;

  const matchedJob: FlitoJob | undefined = selectedJob || (
    visible3d ? flitoJobs.find(job => job.output_id === visible3d.id && job.state === 'succeeded') : undefined
  );
  const resolvedContext = visible3d && remoteContext?.assetId === visible3d.id ? remoteContext : null;
  const resolvedJob = matchedJob || resolvedContext?.job || undefined;
  const stats = resolvedJob?.metrics?.flito;

  useEffect(() => {
    if (!visible3d || matchedJob) return;
    const controller = new AbortController();
    getFlitoAssetContext(visible3d.id, controller.signal).then(data => {
      if (!controller.signal.aborted) {
        setRemoteContext(data ? {assetId: visible3d.id, job: data.job, input_asset: data.input_asset} : null);
      }
    }).catch(() => {
      if (!controller.signal.aborted) setRemoteContext(prev => (prev?.assetId === visible3d.id ? null : prev));
    });
    return () => controller.abort();
  }, [visible3d?.id, Boolean(matchedJob)]);

  const pendingJobs = flitoJobs.filter(isPending).sort((a, b) => a.created - b.created);
  const failedJobs = flitoJobs.filter(job => job.state === 'failed').slice(0, 3);

  const ready = !!caps?.ready;
  const eligible = !!sourceAsset && ready;
  const jobRunning = !!(selectedJob && isPending(selectedJob));
  const jobStopped = !visible3d && selectedJob && (selectedJob.state === 'canceled' || selectedJob.state === 'failed');

  const handleUpload = async (file?: File) => {
    if (!file) return;
    setUploading(true);
    try {
      const asset = await uploadImage(file);
      onSourceAsset(asset);
      onSelect(null);
      setPreviewAsset(null);
      refresh();
    } catch (error) {
      onError(error instanceof Error ? error.message : '图片上传失败。');
    } finally {
      setUploading(false);
    }
  };

  const submit = async () => {
    if (submitting || !eligible || !sourceAsset) return;
    setSubmitting(true);
    try {
      const payload: Record<string, unknown> = {
        kind: 'image_to_3d',
        input_id: sourceAsset.id,
        quality,
        remove_bg: removeBg,
        crop,
        fill_ratio: fillRatio,
        steps: quality === 'quality' ? teacherSteps : fastSteps,
        label,
      };
      if (quality === 'quality') payload.cfg_scale = cfgScale;
      if (subjectSelection) payload.subject_selection = subjectSelection;
      if (seed.trim() !== '') payload.seed = Number(seed);
      const job = await submitFlitoJob(payload);
      onSelect(job.id);
      refresh();
    } catch (error) {
      onError(error instanceof Error ? error.message : '3D 生成任务提交失败。');
    } finally {
      setSubmitting(false);
    }
  };

  const manage = async (name?: string) => {
    if (!managing || manageBusy) return;
    setManageBusy(true);
    setManageError('');
    try {
      if (managing.kind === 'delete') {
        await deleteAsset(managing.asset.id);
        if (previewAsset?.id === managing.asset.id) setPreviewAsset(null);
        if (resultAsset?.id === managing.asset.id) onSelect(null);
      } else if (name !== undefined) {
        const updated = await renameAsset(managing.asset.id, name);
        if (previewAsset?.id === updated.id) setPreviewAsset(updated);
      }
      setManaging(null);
      setPage(1);
      setRevision(v => v + 1);
      refresh();
    } catch (error) {
      setManageError(error instanceof Error ? error.message : '操作失败。');
    } finally {
      setManageBusy(false);
    }
  };

  const openMenu = (button: HTMLButtonElement, asset: Asset) => {
    if (menu?.asset.id === asset.id) {
      setMenu(null);
      return;
    }
    const rect = button.getBoundingClientRect();
    const menuWidth = 184;
    const menuHeight = 168;
    const left = Math.max(8, Math.min(window.innerWidth - menuWidth - 8, rect.right - menuWidth));
    const top = Math.max(8, rect.top - menuHeight - 6);
    setMenu({asset, top, left});
  };

  const spzFilename = (asset: Asset) => `${assetTitle(asset)}.spz`;

  return (
    <div className="studio-grid">
      <aside className="inspector-rail" aria-label="3D 建模参数设置">
        <div className="inspector-scroll">
          <div className="inspector-section">
            <div className="section-head">
              <span className="section-label">输入参考图</span>
              {sourceAsset && <span className="section-meta mono">{dimensions(sourceAsset)}</span>}
            </div>
            <div
              className={`drop-zone ${sourceAsset ? 'has-asset' : ''} ${dragging ? 'dragging' : ''}`}
              onDragOver={e => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={e => { e.preventDefault(); setDragging(false); void handleUpload(e.dataTransfer.files[0]); }}
            >
              {sourceAsset ? (
                <>
                  <div className="drop-thumb checker-surface">
                    <img src={sourceAsset.thumbnail} alt={assetTitle(sourceAsset)}/>
                  </div>
                  <div className="drop-meta">
                    <strong title={assetTitle(sourceAsset)}>{assetTitle(sourceAsset)}</strong>
                    <span className="mono">{dimensions(sourceAsset)} · {sourceAsset.extension.toUpperCase()}</span>
                  </div>
                  <div className="drop-actions">
                    <button
                      type="button"
                      className="icon-btn bordered"
                      aria-label="更换参考图"
                      title="更换参考图"
                      disabled={uploading}
                      onClick={() => fileInput.current?.click()}
                    >
                      {uploading ? <LoaderCircle size={14} className="spin"/> : <ImageIcon size={14}/>}
                    </button>
                    <button
                      type="button"
                      className="icon-btn bordered danger"
                      aria-label="移除参考图"
                      title="移除参考图"
                      onClick={() => onSourceAsset(null)}
                    >
                      <X size={14}/>
                    </button>
                  </div>
                </>
              ) : (
                <button
                  type="button"
                  className="drop-empty-btn"
                  disabled={uploading}
                  onClick={() => fileInput.current?.click()}
                >
                  {uploading ? <LoaderCircle size={18} className="spin"/> : <Upload size={18}/>}
                  <span>{uploading ? '正在上传…' : '拖入或上传单张物体图片'}</span>
                  <small>支持 PNG / JPEG / WebP · 自动重建 3D 高斯</small>
                </button>
              )}
            </div>
            <button
              type="button"
              className="studio-btn full"
              style={{marginTop: 8}}
              onClick={() => setPickerOpen(true)}
            >
              <Images size={14}/>
              <span>从历史上传选择图片</span>
            </button>
            {sourceAsset && (
              <div className="subject-action-row">
                <button
                  type="button"
                  className={`studio-btn full ${subjectSelection ? 'active' : ''}`}
                  onClick={() => setSubjectOpen(true)}
                >
                  <Crosshair size={14}/>
                  <span>{subjectSelection ? '调整已选主体' : '选择主体（SAM 2.1 框选 / 点选）'}</span>
                </button>
                {subjectSelection && (
                  <button
                    type="button"
                    className="icon-btn bordered danger"
                    aria-label="清除主体选区"
                    title="清除主体选区"
                    onClick={() => {
                      setSubjectSelection(null);
                      setSubjectPreviewUrl(prev => { if (prev) URL.revokeObjectURL(prev); return null; });
                    }}
                  >
                    <X size={14}/>
                  </button>
                )}
              </div>
            )}
            {subjectSelection && (
              <small className="field-hint" style={{display: 'block', marginTop: 6, color: 'var(--accent)'}}>
                已指定主体：
                {[
                  subjectSelection.mode === 'manual' ? '手动涂抹' : 'SAM 2.1 智能抠图',
                  subjectSelection.points.length > 0 ? `${subjectSelection.points.length} 个点选` : null,
                  subjectSelection.box ? '已框选范围' : null,
                  subjectSelection.strokes.length > 0 ? `${subjectSelection.strokes.length} 笔精修` : null,
                ].filter(Boolean).join(' · ')}
              </small>
            )}
            <input
              ref={fileInput}
              className="sr-only"
              type="file"
              accept="image/png,image/jpeg,image/webp"
              aria-label="上传用于 3D 重建的图片"
              onChange={e => { void handleUpload(e.target.files?.[0]); e.target.value = ''; }}
            />
          </div>

          <div className="inspector-section">
            <div className="section-head">
              <span className="section-label">生成品质模式</span>
              <span className="section-meta mono">{quality === 'quality' ? 'Teacher FM' : '1-step'}</span>
            </div>
            <div className="seg-track" role="group" aria-label="3D 生成品质模式">
              <button
                type="button"
                className={`seg-btn ${quality === 'fast' ? 'active' : ''}`}
                aria-pressed={quality === 'fast'}
                onClick={() => setQuality('fast')}
              >
                极速原型
              </button>
              <button
                type="button"
                className={`seg-btn ${quality === 'quality' ? 'active' : ''}`}
                aria-pressed={quality === 'quality'}
                onClick={() => setQuality('quality')}
              >
                高质量精雕
              </button>
            </div>
            <small className="field-hint">
              {quality === 'quality'
                ? '官方 Teacher Flow Matching（25 步 Heun + CFG 3.0），显著提升复杂角色与细节轮廓。'
                : 'MeanFlow 1 步蒸馏模型，适合实物快速出图（RX 9070 XT 常驻约 1.3s）。'}
            </small>

            {quality === 'fast' ? (
              <div style={{marginTop: 12}}>
                <div className="section-head">
                  <span className="section-label">MeanFlow 采样步数</span>
                  <span className="section-meta mono">{fastSteps} 步</span>
                </div>
                <div className="seg-track" role="group" aria-label="MeanFlow 采样步数">
                  {FAST_STEP_OPTIONS.map(opt => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`seg-btn mono ${fastSteps === opt.value ? 'active' : ''}`}
                      aria-pressed={fastSteps === opt.value}
                      onClick={() => setFastSteps(opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                <small className="field-hint">{FAST_STEP_OPTIONS.find(o => o.value === fastSteps)?.hint}</small>
              </div>
            ) : (
              <>
                <div style={{marginTop: 12}}>
                  <div className="section-head">
                    <span className="section-label">Heun ODE 采样步数</span>
                    <span className="section-meta mono">{teacherSteps} 步</span>
                  </div>
                  <div className="seg-track" role="group" aria-label="Heun ODE 采样步数">
                    {TEACHER_STEP_OPTIONS.map(opt => (
                      <button
                        key={opt.value}
                        type="button"
                        className={`seg-btn mono ${teacherSteps === opt.value ? 'active' : ''}`}
                        aria-pressed={teacherSteps === opt.value}
                        onClick={() => setTeacherSteps(opt.value)}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                  <small className="field-hint">{TEACHER_STEP_OPTIONS.find(o => o.value === teacherSteps)?.hint}</small>
                </div>

                <div style={{marginTop: 12}}>
                  <div className="section-head">
                    <label className="section-label" htmlFor="flito-cfg">CFG 引导强度</label>
                    <span className="section-meta mono">{cfgScale.toFixed(1)}</span>
                  </div>
                  <input
                    id="flito-cfg"
                    className="studio-range"
                    type="range"
                    min={1.5}
                    max={5.0}
                    step={0.5}
                    value={cfgScale}
                    onChange={e => setCfgScale(Number(e.target.value))}
                  />
                  <small className="field-hint">官方默认 3.0；复杂角色可尝试 3.0–3.5。</small>
                </div>
              </>
            )}
          </div>

          <div className="inspector-section">
            <div className="section-head">
              <span className="section-label">前景预处理</span>
            </div>
            <label className="toggle-row">
              <span>
                <strong>自动移除背景（RMBG-1.4）</strong>
                <small>非透明图自动抠图；已有透明通道则直接沿用</small>
              </span>
              <input type="checkbox" checked={removeBg} onChange={e => setRemoveBg(e.target.checked)}/>
            </label>
            <label className="toggle-row" style={{marginTop: 10}}>
              <span>
                <strong>主体居中裁切</strong>
                <small>沿非透明边界裁切并居中缩放至 518×518</small>
              </span>
              <input type="checkbox" checked={crop} onChange={e => setCrop(e.target.checked)}/>
            </label>
            {crop && (
              <div style={{marginTop: 12}}>
                <div className="section-head">
                  <label className="section-label" htmlFor="flito-fill">主体画面占比</label>
                  <span className="section-meta mono">{Math.round(fillRatio * 100)}%</span>
                </div>
                <input
                  id="flito-fill"
                  className="studio-range"
                  type="range"
                  min={0.5}
                  max={0.95}
                  step={0.05}
                  value={fillRatio}
                  onChange={e => setFillRatio(Number(e.target.value))}
                />
              </div>
            )}
          </div>

          <div className="inspector-section">
            <div className="section-head">
              <label className="section-label" htmlFor="flito-seed">随机种子（可选）</label>
              <span className="section-meta mono">留空随机</span>
            </div>
            <input
              id="flito-seed"
              className="studio-input mono"
              type="number"
              min={0}
              max={4294967295}
              value={seed}
              onChange={e => setSeed(e.target.value)}
              placeholder="留空自动生成"
            />
          </div>

          <div className="inspector-section">
            <div className="section-head">
              <label className="section-label" htmlFor="flito-name">作品名称（可选）</label>
            </div>
            <input
              id="flito-name"
              className="studio-input"
              type="text"
              maxLength={40}
              value={label}
              onChange={e => setLabel(e.target.value)}
              placeholder="用于列表展示与 PLY / SPZ 文件名"
            />
            <div className="spec-strip" style={{marginTop: 12}}>
              <span>推理引擎</span>
              <strong className="mono">FLiTo_HIP · C++20 / ROCm</strong>
            </div>
            {stats && (
              <div className="spec-strip" style={{marginTop: 8}}>
                <span>最近输出</span>
                <strong className="mono">
                  {stats.num_gaussians ? `${(stats.num_gaussians / 1000).toFixed(0)}k 高斯` : '3DGS'}
                  {stats.elapsed_s ? ` · ${stats.elapsed_s.toFixed(2)}s` : ''}
                </strong>
              </div>
            )}
            {!ready && (
              <p className="dialog-error" style={{marginTop: 12, marginBottom: 0}}>
                {caps?.message || '引擎尚未就绪，请先运行 python install.py。'}
              </p>
            )}
          </div>
        </div>

        <div className="inspector-footer">
          <button
            type="button"
            className="cta-submit"
            disabled={!connected || !eligible || uploading || submitting}
            onClick={() => void submit()}
          >
            {submitting ? <LoaderCircle size={17} className="spin"/> : <Sparkles size={17}/>}
            <span>{submitting ? '正在加入队列…' : '生成 3D 高斯模型'}</span>
          </button>
        </div>
      </aside>

      <main className="stage-column" aria-label="3D 高斯互动暗房视口">
        <div className="stage-bar">
          <div className="stage-title-group">
            <h2>{visible3d ? assetTitle(visible3d) : selectedJob ? selectedJob.params.label : '3D 高斯建模视口'}</h2>
            <span className="stage-meta mono">
              {visible3d
                ? [
                    stats?.quality === 'quality'
                      ? `Teacher FM ${stats.steps ?? 25} 步 · CFG ${(stats.cfg_scale ?? 3).toFixed(1)}`
                      : stats?.steps ? `1-step (${stats.steps} 步)` : null,
                    stats?.num_voxels ? `${stats.num_voxels.toLocaleString()} 体素` : null,
                    stats?.num_gaussians ? `${stats.num_gaussians.toLocaleString()} 高斯` : null,
                    stats?.spz_bytes ? `SPZ ${formatBytes(stats.spz_bytes)}` : null,
                    stats?.ply_bytes ? `PLY ${formatBytes(stats.ply_bytes)}` : null,
                  ].filter(Boolean).join(' · ') || '3D Gaussian Splatting'
                : sourceAsset
                  ? `输入 ${dimensions(sourceAsset)} · 准备重建 3D`
                  : '上传单张图片，本地 C++ / HIP 引擎实时重建 3D 高斯模型'}
            </span>
          </div>

          <div className="stage-actions">
            {visible3d && (
              <div className="stage-seg" role="group" aria-label="3D 背景底色">
                <button type="button" aria-pressed={backdrop === 'studio'} onClick={() => setBackdrop('studio')}>暗房</button>
                <button type="button" aria-pressed={backdrop === 'dark'} onClick={() => setBackdrop('dark')}>纯黑</button>
                <button type="button" aria-pressed={backdrop === 'light'} onClick={() => setBackdrop('light')}>浅色</button>
              </div>
            )}

            {visible3d?.spz_url && (
              <a
                href={visible3d.spz_url}
                download={spzFilename(visible3d)}
                className="studio-btn sm"
                title="下载压缩 SPZ v3（体积约 1/10）"
              >
                <ArrowDownToLine size={13}/>
                <span>SPZ</span>
              </a>
            )}

            {visible3d ? (
              <a
                href={visible3d.url}
                download={assetFilename(visible3d)}
                className="studio-btn sm"
                title="下载标准 3DGS PLY 文件"
              >
                <ArrowDownToLine size={13}/>
                <span>PLY</span>
              </a>
            ) : (
              <button type="button" className="icon-btn bordered" disabled aria-label="下载 3D 模型">
                <ArrowDownToLine size={15}/>
              </button>
            )}
          </div>
        </div>

        <div className="stage-body">
          <div className="stage-viewport drafting-bed">
            {visible3d ? (
              <GaussianViewer
                plyUrl={visible3d.url}
                spzUrl={visible3d.spz_url}
                backdrop={backdrop}
                title={assetTitle(visible3d)}
              />
            ) : sourceAsset ? (
              <div className="flito-source-preview">
                <div className="flito-source-frame checker-surface">
                  <img
                    src={subjectPreviewUrl || sourceAsset.url}
                    alt={subjectPreviewUrl ? `${assetTitle(sourceAsset)}（已选主体抠图预览）` : assetTitle(sourceAsset)}
                  />
                </div>
                <div style={{display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap', justifyContent: 'center'}}>
                  <button type="button" className="studio-btn sm" onClick={() => setSubjectOpen(true)}>
                    <Crosshair size={13}/>
                    <span>{subjectSelection ? '调整主体选区' : '选择画面中的主体'}</span>
                  </button>
                  <span className="field-hint">
                    {subjectSelection
                      ? '已锁定自定义主体，点击左侧「生成 3D 高斯模型」开始重建。'
                      : '复杂背景或多物体场景可点击「选择画面中的主体」通过 SAM 2.1 精准隔离。'}
                  </span>
                </div>
              </div>
            ) : (
              <div className="stage-empty">
                <BrandMark size={40}/>
                <h3>FLiTo_HIP · AMD ROCm C++20/HIP 3D Engine</h3>
                <p>支持 Apple FLiTo 1-step MeanFlow 与 Teacher FM 25 步 Heun 精雕，内置 SAM 2.1 主体分割与 WebGL2 SH3 实时预览。</p>
              </div>
            )}

            {jobRunning && selectedJob && (
              <div className="stage-live-pill live-svg" role="status">
                <span className="live-pulse-dot"/>
                <span>{selectedJob.stage || '正在生成 3D 模型…'}</span>
                {selectedJob.progress.total ? (
                  <span className="mono">{selectedJob.progress.current || 0}/{selectedJob.progress.total}</span>
                ) : null}
                {selectedJob.started && (
                  <span className="mono">{duration(Math.max(0, state.server_time - selectedJob.started))}</span>
                )}
                <button
                  type="button"
                  className="pill-cancel"
                  disabled={selectedJob.state === 'cancelling' || canceling}
                  onClick={async () => {
                    setCanceling(true);
                    try { await onCancel(selectedJob.id); } finally { setCanceling(false); }
                  }}
                >
                  取消
                </button>
              </div>
            )}

            {jobStopped && selectedJob && (
              <div className="stage-live-pill" role="alert">
                <AlertCircle size={14} style={{color: 'var(--status-danger)'}}/>
                <span>{selectedJob.error || (selectedJob.state === 'canceled' ? '3D 任务已取消' : '3D 任务执行失败')}</span>
              </div>
            )}
          </div>
        </div>

        <section className="filmstrip" aria-label="3D 作品列表">
          <div className="filmstrip-head">
            <div className="filmstrip-title">
              3D 高斯作品
              <span className="count mono">{libraryTotal}</span>
            </div>
            {libraryTotal > 100 && (
              <div className="filmstrip-actions">
                <button type="button" className="icon-btn" disabled={page <= 1} onClick={() => setPage(p => Math.max(1, p - 1))} aria-label="上一页">
                  <ChevronLeft size={14}/>
                </button>
                <span className="mono" style={{fontSize: 11, color: 'var(--ink-muted)'}}>{page}</span>
                <button type="button" className="icon-btn" disabled={assets.length < 100} onClick={() => setPage(p => p + 1)} aria-label="下一页">
                  <ChevronRight size={14}/>
                </button>
              </div>
            )}
          </div>

          <div className="filmstrip-track">
            {pendingJobs.map(job => (
              <div
                key={job.id}
                role="button"
                tabIndex={0}
                className={`strip-card pending ${selected === job.id ? 'selected' : ''}`}
                onClick={() => onSelect(job.id)}
                onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(job.id); } }}
              >
                <span className="strip-badge"><LoaderCircle size={10} className="spin"/></span>
                <div className="strip-placeholder">
                  <LoaderCircle size={18} className="spin"/>
                  <span style={{fontSize: 10}}>{job.state === 'running' ? '生成中' : '排队中'}</span>
                </div>
                <div className="strip-caption">{job.params.label}</div>
              </div>
            ))}

            {failedJobs.map(job => (
              <div
                key={job.id}
                role="button"
                tabIndex={0}
                className={`strip-card failed ${selected === job.id ? 'selected' : ''}`}
                onClick={() => onSelect(job.id)}
                onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(job.id); } }}
              >
                <div className="strip-placeholder">
                  <AlertCircle size={16}/>
                  <span style={{fontSize: 10}}>失败</span>
                </div>
                <div className="strip-caption">{job.params.label}</div>
              </div>
            ))}

            {assets.map(asset => {
              const activeCard = visible3d?.id === asset.id;
              return (
                <div
                  key={asset.id}
                  role="button"
                  tabIndex={0}
                  className={`strip-card ${activeCard ? 'selected' : ''}`}
                  onClick={() => { onSelect(null); setPreviewAsset(asset); }}
                  onKeyDown={e => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      onSelect(null);
                      setPreviewAsset(asset);
                    }
                  }}
                >
                  <span className="strip-badge mono"><Box size={10}/></span>
                  <img src={asset.thumbnail} alt={assetTitle(asset)} loading="lazy"/>
                  <button
                    type="button"
                    className="strip-more"
                    aria-label="更多操作"
                    onClick={e => { e.stopPropagation(); openMenu(e.currentTarget, asset); }}
                  >
                    <EllipsisVertical size={13}/>
                  </button>
                  <div className="strip-caption" title={assetTitle(asset)}>{assetTitle(asset)}</div>
                </div>
              );
            })}

            {pendingJobs.length === 0 && failedJobs.length === 0 && assets.length === 0 && (
              <div className="strip-empty">尚无 3D 高斯作品，上传单张图片即可开始重建。</div>
            )}
          </div>
        </section>
      </main>

      {menu && (
        <div ref={menuRef} className="context-menu" style={{top: menu.top, left: menu.left}} role="menu">
          {menu.asset.spz_url && (
            <a href={menu.asset.spz_url} download={spzFilename(menu.asset)} onClick={() => setMenu(null)}>
              <ArrowDownToLine size={13}/><span>下载 SPZ（压缩）</span>
            </a>
          )}
          <a href={menu.asset.url} download={assetFilename(menu.asset)} onClick={() => setMenu(null)}>
            <ArrowDownToLine size={13}/><span>下载 PLY（标准）</span>
          </a>
          <button type="button" onClick={() => { setManaging({kind: 'rename', asset: menu.asset}); setMenu(null); }}>
            <Pencil size={13}/><span>重命名</span>
          </button>
          <button type="button" className="danger" onClick={() => { setManaging({kind: 'delete', asset: menu.asset}); setMenu(null); }}>
            <Trash2 size={13}/><span>删除 3D 作品</span>
          </button>
        </div>
      )}

      {pickerOpen && (
        <ImagePickerModal
          onSelect={asset => { onSourceAsset(asset); onSelect(null); setPreviewAsset(null); }}
          onClose={() => setPickerOpen(false)}
        />
      )}

      {subjectOpen && sourceAsset && (
        <SubjectSelectorModal
          key={sourceAsset.id}
          source={sourceAsset}
          removeBg={removeBg}
          value={subjectSelection}
          onClose={() => setSubjectOpen(false)}
          onApply={(nextSel, previewUrl) => {
            setSubjectSelection(nextSel);
            setSubjectPreviewUrl(prev => {
              if (prev && prev !== previewUrl) URL.revokeObjectURL(prev);
              return previewUrl;
            });
            setSubjectOpen(false);
          }}
        />
      )}

      {managing?.kind === 'rename' && (
        <RenameDialog
          key={managing.asset.id}
          asset={managing.asset}
          busy={manageBusy}
          error={manageError}
          onClose={() => setManaging(null)}
          onConfirm={name => void manage(name)}
        />
      )}

      {managing?.kind === 'delete' && (
        <ConfirmDialog
          title="删除 3D 作品"
          description={`删除「${assetTitle(managing.asset)}」的 PLY、SPZ 和缩略图？删除后无法恢复。`}
          confirmLabel="确认删除"
          busy={manageBusy}
          error={manageError}
          onClose={() => setManaging(null)}
          onConfirm={() => void manage()}
        />
      )}
    </div>
  );
}
