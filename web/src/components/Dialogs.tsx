import { LoaderCircle, X } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { assetTitle, type Asset } from '../types';

export function Dialog({
  title, onClose, children, className = '',
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
  className?: string;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      aria-label={title}
      onCancel={event => { event.preventDefault(); onClose(); }}
      onClick={event => { if (event.target === event.currentTarget) onClose(); }}
      className={`dialog ${className}`}
    >
      <div className="dialog-inner">
        <div className="dialog-title">
          <h2>{title}</h2>
          <button type="button" className="icon-btn" aria-label="关闭对话框" onClick={onClose}>
            <X size={18}/>
          </button>
        </div>
        <div className="dialog-body">{children}</div>
      </div>
    </dialog>
  );
}

export function RenameDialog({
  asset, busy, error, onClose, onConfirm,
}: {
  asset: Asset;
  busy: boolean;
  error: string;
  onClose: () => void;
  onConfirm: (name: string) => void;
}) {
  const [name, setName] = useState(assetTitle(asset));
  return (
    <Dialog title="重命名 3D 作品" onClose={() => { if (!busy) onClose(); }} className="compact">
      <form
        onSubmit={e => {
          e.preventDefault();
          if (name.trim()) onConfirm(name.trim());
        }}
      >
        <input
          className="studio-input"
          type="text"
          maxLength={80}
          autoFocus
          value={name}
          onChange={e => setName(e.target.value)}
        />
        {error && <p className="dialog-error">{error}</p>}
        <div className="dialog-actions" style={{display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 14}}>
          <button type="button" className="studio-btn" disabled={busy} onClick={onClose}>取消</button>
          <button type="submit" className="studio-btn active" disabled={busy || !name.trim()}>
            {busy ? <LoaderCircle size={13} className="spin"/> : null}
            <span>保存</span>
          </button>
        </div>
      </form>
    </Dialog>
  );
}

export function ConfirmDialog({
  title, description, confirmLabel, busy, error, onClose, onConfirm,
}: {
  title: string;
  description: string;
  confirmLabel: string;
  busy: boolean;
  error: string;
  onClose: () => void;
  onConfirm: () => void;
}) {
  return (
    <Dialog title={title} onClose={() => { if (!busy) onClose(); }} className="compact">
      <p style={{margin: 0, color: 'var(--ink-secondary)', fontSize: 13, lineHeight: 1.55}}>{description}</p>
      {error && <p className="dialog-error">{error}</p>}
      <div className="dialog-actions" style={{display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 14}}>
        <button type="button" className="studio-btn" disabled={busy} onClick={onClose}>取消</button>
        <button type="button" className="studio-btn danger" disabled={busy} onClick={onConfirm}>
          {busy ? <LoaderCircle size={13} className="spin"/> : null}
          <span>{confirmLabel}</span>
        </button>
      </div>
    </Dialog>
  );
}
