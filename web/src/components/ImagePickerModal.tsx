import { Image as ImageIcon, LoaderCircle, Search, X } from 'lucide-react';
import { useEffect, useState } from 'react';
import { getLibrary } from '../api';
import { assetTitle, dimensions, type Asset } from '../types';

interface Props {
  onSelect: (asset: Asset) => void;
  onClose: () => void;
}

export function ImagePickerModal({ onSelect, onClose }: Props) {
  const [items, setItems] = useState<Asset[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError('');
    getLibrary(1, 'image', query, controller.signal)
      .then(data => setItems(data.items.filter(i => i.media_type === 'image')))
      .catch(err => {
        if (!controller.signal.aborted) setError(err instanceof Error ? err.message : '无法加载图片库。');
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [query]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [onClose]);

  return (
    <div className="dialog-backdrop" onMouseDown={e => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="dialog-panel lg" role="dialog" aria-modal="true" aria-label="从历史图片选择">
        <div className="dialog-head">
          <h2>从已上传图片中选择</h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="关闭">
            <X size={16}/>
          </button>
        </div>
        <div className="dialog-body">
          <div className="search-field" style={{marginBottom: 12}}>
            <Search size={14}/>
            <input
              type="search"
              value={query}
              onChange={e => setQuery(e.target.value)}
              placeholder="搜索文件名…"
            />
          </div>
          {error && <p className="dialog-error">{error}</p>}
          {loading ? (
            <div style={{padding: 40, textAlign: 'center', color: 'var(--ink-muted)'}}>
              <LoaderCircle size={20} className="spin"/>
            </div>
          ) : items.length === 0 ? (
            <div style={{padding: 40, textAlign: 'center', color: 'var(--ink-muted)'}}>
              <ImageIcon size={24} style={{marginBottom: 8, opacity: 0.6}}/>
              <p style={{margin: 0, fontSize: 13}}>暂无已上传的图片，请先在左侧拖入或上传。</p>
            </div>
          ) : (
            <div className="library-grid" style={{maxHeight: '56vh', overflowY: 'auto'}}>
              {items.map(asset => (
                <button
                  key={asset.id}
                  type="button"
                  className="library-card"
                  style={{textAlign: 'left', padding: 0}}
                  onClick={() => { onSelect(asset); onClose(); }}
                >
                  <div className="library-thumb checker-surface">
                    <img src={asset.thumbnail} alt={assetTitle(asset)}/>
                  </div>
                  <div className="library-meta">
                    <strong title={assetTitle(asset)}>{assetTitle(asset)}</strong>
                    <span className="mono">{dimensions(asset)}</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
