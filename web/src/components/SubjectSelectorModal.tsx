import {
  Eraser, Eye, LoaderCircle, MinusCircle, Paintbrush, PlusCircle, RotateCcw, Sparkles, Square, Trash2,
} from 'lucide-react';
import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { previewFlitoSegment } from '../api';
import type { Asset, MaskStroke, SubjectSelection } from '../types';
import { Dialog } from './Dialogs';

type Tool = 'box' | 'pos' | 'neg' | 'keep' | 'exclude';
type LabeledPoint = [number, number, 0 | 1];

interface Props {
  source: Asset;
  removeBg: boolean;
  value?: SubjectSelection | null;
  initialPreviewUrl?: string | null;
  onApply: (selection: SubjectSelection | null, previewUrl: string | null) => void;
  onClose: () => void;
}

type HistoryAction =
  | {kind: 'point'}
  | {kind: 'box'; prev: [number, number, number, number] | null}
  | {kind: 'stroke'};

function normalizePoints(pts?: SubjectSelection['points']): LabeledPoint[] {
  if (!pts) return [];
  return pts.map(p => [p[0], p[1], p.length === 3 ? (p[2] ? 1 : 0) : 1]);
}

export function SubjectSelectorModal({source, removeBg, value, initialPreviewUrl, onApply, onClose}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const strokeBufRef = useRef<HTMLCanvasElement | null>(null);

  const [mode, setMode] = useState<'smart' | 'manual'>(value?.mode || 'smart');
  const [tool, setTool] = useState<Tool>(value?.mode === 'manual' ? 'keep' : 'box');
  const [brush, setBrush] = useState(0.06);
  const [feather, setFeather] = useState(value?.feather ?? 2);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState('');

  const [points, setPoints] = useState<LabeledPoint[]>(() => normalizePoints(value?.points));
  const [box, setBox] = useState<[number, number, number, number] | null>(() => (value?.box ? [...value.box] as [number, number, number, number] : null));
  const strokesRef = useRef<MaskStroke[]>(structuredClone(value?.strokes || []));
  const [strokeCount, setStrokeCount] = useState(strokesRef.current.length);
  const historyRef = useRef<HistoryAction[]>([]);
  const [historyLen, setHistoryLen] = useState(0);

  const [viewMode, setViewMode] = useState<'edit' | 'cutout'>('edit');
  const [previewUrl, setPreviewUrl] = useState<string | null>(initialPreviewUrl || null);
  const [previewDirty, setPreviewDirty] = useState(!initialPreviewUrl);
  const [previewing, setPreviewing] = useState(false);
  const [previewInfo, setPreviewInfo] = useState('');
  const ownedUrlsRef = useRef<string[]>([]);
  const previewAbortRef = useRef<AbortController | null>(null);

  const dragStartRef = useRef<[number, number] | null>(null);
  const dragBoxRef = useRef<[number, number, number, number] | null>(null);
  const paintingRef = useRef(false);

  const width = Math.round(source.width * Math.min(1, 1024 / Math.max(source.width, source.height)));
  const height = Math.round(source.height * Math.min(1, 1024 / Math.max(source.width, source.height)));

  useEffect(() => {
    return () => {
      previewAbortRef.current?.abort();
      for (const url of ownedUrlsRef.current) URL.revokeObjectURL(url);
    };
  }, []);

  const drawOverlay = (
    curBox: [number, number, number, number] | null = dragBoxRef.current ?? box,
    curPoints: LabeledPoint[] = points,
  ) => {
    const display = canvasRef.current;
    if (!display) return;
    const out = display.getContext('2d')!;
    out.clearRect(0, 0, width, height);

    if (curBox) {
      const x0 = curBox[0] * width;
      const y0 = curBox[1] * height;
      const bw = (curBox[2] - curBox[0]) * width;
      const bh = (curBox[3] - curBox[1]) * height;
      out.save();
      out.fillStyle = 'rgba(8, 10, 14, 0.45)';
      out.fillRect(0, 0, width, y0);
      out.fillRect(0, y0 + bh, width, height - (y0 + bh));
      out.fillRect(0, y0, x0, bh);
      out.fillRect(x0 + bw, y0, width - (x0 + bw), bh);
      out.strokeStyle = '#60a5fa';
      out.lineWidth = 2;
      out.setLineDash([6, 4]);
      out.strokeRect(x0 + 1, y0 + 1, Math.max(1, bw - 2), Math.max(1, bh - 2));
      out.restore();
    }

    if (strokesRef.current.length > 0) {
      const buf = strokeBufRef.current || (strokeBufRef.current = document.createElement('canvas'));
      buf.width = width;
      buf.height = height;
      const bctx = buf.getContext('2d')!;

      const renderLayer = (eraseTarget: boolean, color: string) => {
        bctx.clearRect(0, 0, width, height);
        for (const st of strokesRef.current) {
          const isTarget = st.erase === eraseTarget;
          bctx.globalCompositeOperation = isTarget ? 'source-over' : 'destination-out';
          bctx.strokeStyle = '#fff';
          bctx.fillStyle = '#fff';
          bctx.lineWidth = Math.max(1, st.size * Math.min(width, height));
          bctx.lineCap = 'round';
          bctx.lineJoin = 'round';
          bctx.beginPath();
          const [first, ...rest] = st.points;
          bctx.moveTo(first[0] * (width - 1), first[1] * (height - 1));
          for (const pt of rest) bctx.lineTo(pt[0] * (width - 1), pt[1] * (height - 1));
          bctx.stroke();
          bctx.beginPath();
          bctx.arc(first[0] * (width - 1), first[1] * (height - 1), bctx.lineWidth / 2, 0, Math.PI * 2);
          bctx.fill();
        }
        bctx.globalCompositeOperation = 'source-in';
        bctx.fillStyle = color;
        bctx.fillRect(0, 0, width, height);
        bctx.globalCompositeOperation = 'source-over';
        out.drawImage(buf, 0, 0);
      };

      renderLayer(false, 'rgba(34, 197, 94, 0.44)');
      renderLayer(true, 'rgba(239, 68, 68, 0.48)');
    }

    curPoints.forEach(pt => {
      const px = pt[0] * width;
      const py = pt[1] * height;
      const isPos = pt[2] === 1;
      out.save();
      out.beginPath();
      out.arc(px, py, 10, 0, Math.PI * 2);
      out.fillStyle = isPos ? 'rgba(16, 185, 129, 0.92)' : 'rgba(239, 68, 68, 0.92)';
      out.fill();
      out.lineWidth = 2.5;
      out.strokeStyle = '#ffffff';
      out.stroke();
      out.fillStyle = '#ffffff';
      out.font = 'bold 13px ui-monospace, monospace';
      out.textAlign = 'center';
      out.textBaseline = 'middle';
      out.fillText(isPos ? '+' : '−', px, py + 0.5);
      out.restore();
    });
  };

  useEffect(() => {
    drawOverlay();
  }, [box, points, strokeCount, viewMode]);

  const toNorm = (event: PointerEvent<HTMLCanvasElement>): [number, number] => {
    const rect = event.currentTarget.getBoundingClientRect();
    return [
      Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)),
      Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)),
    ];
  };

  const buildSelection = (
    curMode = mode,
    curBox = box,
    curPoints = points,
    curStrokes = strokesRef.current,
    curFeather = feather,
  ): SubjectSelection | null => {
    const hasAny = !!curBox || curPoints.length > 0 || curStrokes.length > 0;
    if (!hasAny) return null;
    return {
      width: source.width,
      height: source.height,
      mode: curMode,
      box: curBox ? [...curBox] as [number, number, number, number] : null,
      points: curPoints.map(p => [p[0], p[1], p[2]]),
      strokes: structuredClone(curStrokes),
      feather: curFeather,
    };
  };

  const runPreview = async (overrideSel?: SubjectSelection | null, switchView = false) => {
    const sel = overrideSel !== undefined ? overrideSel : buildSelection();
    if (mode === 'manual' && (!sel || !sel.strokes.some(s => !s.erase))) {
      setError('手动涂抹模式请先用「保留笔刷」涂抹主体区域。');
      return;
    }
    previewAbortRef.current?.abort();
    const controller = new AbortController();
    previewAbortRef.current = controller;
    setPreviewing(true);
    setError('');
    try {
      const {blob, metrics} = await previewFlitoSegment(source.id, removeBg, sel, controller.signal);
      if (controller.signal.aborted) return;
      const url = URL.createObjectURL(blob);
      ownedUrlsRef.current.push(url);
      setPreviewUrl(url);
      setPreviewDirty(false);
      const fg = Number(metrics.foreground_pixels || 0);
      const tot = Number(metrics.total_pixels || 1);
      const elapsed = Number(metrics.elapsed_s || 0);
      const pct = tot > 0 ? ((fg / tot) * 100).toFixed(1) : '0';
      setPreviewInfo(`SAM 2.1 主体占比 ${pct}% · ${Math.round(elapsed * 1000)} ms`);
      if (switchView) setViewMode('cutout');
    } catch (err) {
      if (!controller.signal.aborted) {
        setError(err instanceof Error ? err.message : '主体抠图预览失败。');
      }
    } finally {
      if (!controller.signal.aborted) setPreviewing(false);
    }
  };

  const onPointerDown = (event: PointerEvent<HTMLCanvasElement>) => {
    if (!loaded || viewMode !== 'edit' || (event.pointerType === 'mouse' && event.button !== 0)) return;
    setError('');
    const pt = toNorm(event);

    if (tool === 'pos' || tool === 'neg') {
      const hitIdx = points.findIndex(p => Math.hypot((p[0] - pt[0]) * width, (p[1] - pt[1]) * height) < 16);
      if (hitIdx >= 0) {
        const nextPts = points.filter((_, i) => i !== hitIdx);
        setPoints(nextPts);
        setPreviewDirty(true);
        if (nextPts.length > 0 || box) {
          void runPreview(buildSelection(mode, box, nextPts, strokesRef.current, feather), false);
        }
        return;
      }
      if (points.length >= 16) {
        setError('最多支持 16 个主体/排除点。');
        return;
      }
      const nextPts: LabeledPoint[] = [...points, [pt[0], pt[1], tool === 'pos' ? 1 : 0]];
      setPoints(nextPts);
      historyRef.current.push({kind: 'point'});
      setHistoryLen(historyRef.current.length);
      setPreviewDirty(true);
      void runPreview(buildSelection(mode, box, nextPts, strokesRef.current, feather), false);
      return;
    }

    if (tool === 'box') {
      event.currentTarget.setPointerCapture(event.pointerId);
      dragStartRef.current = pt;
      dragBoxRef.current = [pt[0], pt[1], pt[0], pt[1]];
      drawOverlay(dragBoxRef.current, points);
      return;
    }

    if (strokesRef.current.length >= 64) {
      setError('最多支持 64 笔，请撤销或清空部分笔画。');
      return;
    }
    if (strokesRef.current.reduce((s, item) => s + item.points.length, 0) >= 2000) {
      setError('笔画点数过多，请简化涂抹。');
      return;
    }
    event.currentTarget.setPointerCapture(event.pointerId);
    paintingRef.current = true;
    strokesRef.current.push({points: [pt], size: brush, erase: tool === 'exclude'});
    historyRef.current.push({kind: 'stroke'});
    setHistoryLen(historyRef.current.length);
    setStrokeCount(strokesRef.current.length);
    setPreviewDirty(true);
    drawOverlay();
  };

  const onPointerMove = (event: PointerEvent<HTMLCanvasElement>) => {
    const pt = toNorm(event);
    if (dragStartRef.current) {
      const [sx, sy] = dragStartRef.current;
      dragBoxRef.current = [Math.min(sx, pt[0]), Math.min(sy, pt[1]), Math.max(sx, pt[0]), Math.max(sy, pt[1])];
      drawOverlay(dragBoxRef.current, points);
      return;
    }
    if (!paintingRef.current) return;
    const stroke = strokesRef.current.at(-1)!;
    const prev = stroke.points.at(-1)!;
    if (Math.hypot((pt[0] - prev[0]) * width, (pt[1] - prev[1]) * height) < 2) return;
    if (strokesRef.current.reduce((s, item) => s + item.points.length, 0) >= 2000) return;
    stroke.points.push(pt);
    drawOverlay();
  };

  const onPointerUp = () => {
    if (dragStartRef.current) {
      const finalBox = dragBoxRef.current;
      dragStartRef.current = null;
      dragBoxRef.current = null;
      if (finalBox && (finalBox[2] - finalBox[0]) >= 0.025 && (finalBox[3] - finalBox[1]) >= 0.025) {
        historyRef.current.push({kind: 'box', prev: box});
        setHistoryLen(historyRef.current.length);
        setBox(finalBox);
        setPreviewDirty(true);
        if (mode === 'smart') {
          void runPreview(buildSelection(mode, finalBox, points, strokesRef.current, feather), false);
        }
      } else {
        drawOverlay(box, points);
      }
      return;
    }
    if (paintingRef.current) {
      paintingRef.current = false;
      setStrokeCount(strokesRef.current.length);
    }
  };

  const undo = () => {
    const last = historyRef.current.pop();
    setHistoryLen(historyRef.current.length);
    if (!last) return;
    if (last.kind === 'point') {
      setPoints(prev => prev.slice(0, -1));
    } else if (last.kind === 'box') {
      setBox(last.prev);
    } else {
      strokesRef.current.pop();
      setStrokeCount(strokesRef.current.length);
      drawOverlay();
    }
    setPreviewDirty(true);
  };

  const clearAll = () => {
    setPoints([]);
    setBox(null);
    strokesRef.current = [];
    setStrokeCount(0);
    historyRef.current = [];
    setHistoryLen(0);
    setPreviewDirty(true);
    setPreviewInfo('');
    setViewMode('edit');
    drawOverlay(null, []);
  };

  const applySelection = () => {
    const sel = buildSelection();
    if (mode === 'manual' && (!sel || !sel.strokes.some(s => !s.erase))) {
      setError('手动涂抹模式请先用「保留笔刷」涂抹主体区域。');
      return;
    }
    const handoffUrl = (!previewDirty && previewUrl) ? previewUrl : null;
    if (handoffUrl) {
      ownedUrlsRef.current = ownedUrlsRef.current.filter(u => u !== handoffUrl);
    }
    onApply(sel, handoffUrl);
  };

  const hasSelection = !!box || points.length > 0 || strokeCount > 0;
  const posCount = points.filter(p => p[2] === 1).length;
  const negCount = points.filter(p => p[2] === 0).length;

  return (
    <Dialog title="选择 3D 重建主体（SAM 2.1 实时分割）" onClose={onClose} className="mask-dialog subject-dialog">
      <p className="dialog-note" style={{marginTop: 0, marginBottom: 10}}>
        {mode === 'smart'
          ? '直接拖动「框选主体」框住想要的角色（推荐，约 40ms 自动剥离背景与灯泡/星星特效），再用「保留点 (+) / 排除点 (−)」或笔刷精细微调，并可随时切换「抠图结果」确认效果。'
          : '手动模式直接以绿色「保留笔刷」绘制的区域作为 3D 主体。'}
      </p>

      <div className="subject-toolbar">
        <div className="stage-seg" role="group" aria-label="主体识别模式">
          <button
            type="button"
            aria-pressed={mode === 'smart'}
            onClick={() => {setMode('smart'); setPreviewDirty(true);}}
          >
            SAM 2.1 智能选主体
          </button>
          <button
            type="button"
            aria-pressed={mode === 'manual'}
            onClick={() => {setMode('manual'); if (tool === 'pos' || tool === 'neg' || tool === 'box') setTool('keep'); setPreviewDirty(true);}}
          >
            纯手动涂抹
          </button>
        </div>

        <div className="stage-seg" role="tablist" aria-label="视图切换" style={{marginLeft: 'auto'}}>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === 'edit'}
            onClick={() => setViewMode('edit')}
          >
            编辑选区
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === 'cutout'}
            disabled={!previewUrl && !previewing}
            onClick={() => setViewMode('cutout')}
          >
            <Eye size={13}/>抠图结果
          </button>
        </div>
      </div>

      <div className="mask-tools" style={{marginTop: 8}}>
        <button
          type="button"
          className={`studio-btn sm ${tool === 'box' ? 'active' : ''}`}
          aria-pressed={tool === 'box'}
          onClick={() => {setTool('box'); setViewMode('edit');}}
          title="拖动矩形框框住主体（推荐第一步，SAM 2.1 精准抠出整个角色）"
        >
          <Square size={14}/>框选主体
          {box && <span className="mono">✓</span>}
        </button>
        {mode === 'smart' && (
          <>
            <button
              type="button"
              className={`studio-btn sm ${tool === 'pos' ? 'active' : ''}`}
              aria-pressed={tool === 'pos'}
              onClick={() => {setTool('pos'); setViewMode('edit');}}
              title="绿色 + 点：点击需要包含的部位（再次点击圆点可移除）"
            >
              <PlusCircle size={14}/>保留点
              {posCount > 0 && <span className="mono">({posCount})</span>}
            </button>
            <button
              type="button"
              className={`studio-btn sm ${tool === 'neg' ? 'active' : ''}`}
              aria-pressed={tool === 'neg'}
              onClick={() => {setTool('neg'); setViewMode('edit');}}
              title="红色 − 点：点击需要排除的干扰物或背景（再次点击圆点可移除）"
            >
              <MinusCircle size={14}/>排除点
              {negCount > 0 && <span className="mono">({negCount})</span>}
            </button>
          </>
        )}
        <button
          type="button"
          className={`studio-btn sm ${tool === 'keep' ? 'active' : ''}`}
          aria-pressed={tool === 'keep'}
          onClick={() => {setTool('keep'); setViewMode('edit');}}
          title="绿色笔刷：手动补全发丝/尾尖等细节"
        >
          <Paintbrush size={14}/>保留笔
        </button>
        <button
          type="button"
          className={`studio-btn sm ${tool === 'exclude' ? 'active' : ''}`}
          aria-pressed={tool === 'exclude'}
          onClick={() => {setTool('exclude'); setViewMode('edit');}}
          title="红色笔刷：手动擦除多余部分"
        >
          <Eraser size={14}/>排除笔
        </button>

        <button
          type="button"
          className="icon-btn bordered"
          aria-label="撤销"
          title="撤销上一步"
          disabled={!historyLen}
          onClick={undo}
        >
          <RotateCcw size={15}/>
        </button>
        <button
          type="button"
          className="icon-btn bordered danger"
          aria-label="清空全部选区"
          title="清空全部选区"
          disabled={!hasSelection}
          onClick={clearAll}
        >
          <Trash2 size={15}/>
        </button>

        <button
          type="button"
          className="studio-btn sm"
          style={{marginLeft: 'auto'}}
          disabled={!loaded || previewing}
          onClick={() => void runPreview(undefined, true)}
        >
          {previewing ? <LoaderCircle size={13} className="spin"/> : <Sparkles size={13}/>}
          <span>{previewing ? '分割中…' : '预览抠图'}</span>
        </button>
      </div>

      {(tool === 'keep' || tool === 'exclude' || mode === 'manual') && (
        <div className="mask-sliders">
          <label>
            笔刷大小
            <input
              aria-label="笔刷大小"
              type="range"
              min={0.01}
              max={0.25}
              step={0.01}
              value={brush}
              onChange={event => setBrush(Number(event.target.value))}
            />
            <span className="mono">{Math.round(brush * 100)}%</span>
          </label>
          <label>
            笔刷羽化
            <input
              aria-label="笔刷羽化"
              type="range"
              min={0}
              max={12}
              step={1}
              value={feather}
              onChange={event => {setFeather(Number(event.target.value)); setPreviewDirty(true);}}
            />
            <span className="mono">{feather} px</span>
          </label>
        </div>
      )}

      <div className="mask-stage checker-surface" style={{aspectRatio: `${source.width}/${source.height}`}}>
        {viewMode === 'cutout' && previewUrl ? (
          <img
            src={previewUrl}
            alt="SAM 2.1 主体抠图预览结果"
            draggable={false}
          />
        ) : (
          <>
            <img
              src={source.url}
              alt="选择主体的原图"
              draggable={false}
              onLoad={() => setLoaded(true)}
              onError={() => setError('原图加载失败，请关闭后重试。')}
            />
            {previewUrl && !previewDirty && (
              <img
                src={previewUrl}
                alt=""
                aria-hidden="true"
                className="subject-cutout-hint"
                draggable={false}
              />
            )}
            <canvas
              ref={canvasRef}
              width={width}
              height={height}
              className={`subject-canvas tool-${tool}`}
              aria-label="在原图上框选、点选或涂抹 3D 主体"
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              onPointerCancel={onPointerUp}
              onLostPointerCapture={onPointerUp}
            />
          </>
        )}
      </div>

      <div className="subject-status-bar">
        <span className="field-hint mono">
          {previewInfo || (hasSelection
            ? [
                box ? '已框选主体' : null,
                posCount > 0 ? `+${posCount} 保留点` : null,
                negCount > 0 ? `−${negCount} 排除点` : null,
                strokeCount > 0 ? `${strokeCount} 笔精修` : null,
              ].filter(Boolean).join(' · ')
            : '拖动「框选主体」或点击「保留点」即可实时预览抠图')}
        </span>
        {previewUrl && !previewDirty && viewMode === 'edit' && (
          <button type="button" className="filmstrip-link" onClick={() => setViewMode('cutout')}>
            切换查看纯透明抠图 →
          </button>
        )}
      </div>

      {error && <p className="dialog-error" role="alert" style={{marginTop: 10, marginBottom: 0}}>{error}</p>}

      <div className="dialog-footer">
        <button type="button" className="studio-btn" onClick={onClose}>取消</button>
        <button type="button" className="studio-btn primary" disabled={!loaded || previewing} onClick={applySelection}>
          {hasSelection ? '应用主体选区' : '使用整图自动识别'}
        </button>
      </div>
    </Dialog>
  );
}
