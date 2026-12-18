import { AlertCircle, Github, LoaderCircle, X } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { cancelJob, getSnapshot } from './api';
import { BrandMark } from './components/BrandMark';
import { FlitoWorkspace } from './components/FlitoWorkspace';
import { isPending, type Asset, type Snapshot } from './types';

export default function App() {
  const [state, setState] = useState<Snapshot | null>(null);
  const [connected, setConnected] = useState(true);
  const [selected, setSelected] = useState<string | null>(null);
  const [previewAsset, setPreviewAsset] = useState<Asset | null>(null);
  const [sourceAsset, setSourceAsset] = useState<Asset | null>(null);
  const [error, setError] = useState('');

  const refresh = useCallback(() => {
    getSnapshot()
      .then(data => { setState(data); setConnected(true); })
      .catch(() => setConnected(false));
  }, []);

  useEffect(() => {
    let active = true;
    const poll = () => {
      getSnapshot()
        .then(data => { if (active) { setState(data); setConnected(true); } })
        .catch(() => { if (active) setConnected(false); });
    };
    poll();
    const hasPending = state?.flito_jobs.some(isPending);
    const id = window.setInterval(poll, hasPending ? 650 : 2500);
    return () => { active = false; window.clearInterval(id); };
  }, [state?.flito_jobs.some(isPending)]);

  const handleCancel = async (id: string) => {
    try {
      await cancelJob(id);
      refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : '取消失败。');
    }
  };

  const residency = state?.residency?.state;
  const online = connected && !!state?.flito_capabilities?.ready;

  return (
    <div className="app-shell">
      <header className="studio-header">
        <div className="brand-lockup">
          <BrandMark size={20}/>
          <h1>FLiTo_HIP</h1>
          <span className="mono" style={{fontSize: 11, color: 'var(--ink-muted)', marginLeft: 4}}>
            Apple FLiTo · C++20/HIP
          </span>
        </div>

        <div className="header-actions">
          <span className={`status-pill ${online ? 'ok' : 'warn'}`}>
            <span className="status-dot"/>
            <span>
              {!connected
                ? '连接中断'
                : !state?.flito_capabilities?.ready
                  ? '引擎未就绪'
                  : residency === 'running'
                    ? 'GPU 推理中'
                    : residency === 'resident'
                      ? '显存常驻'
                      : '就绪'}
            </span>
          </span>
          <a
            href="https://github.com/hibobmaster/FLiTo_HIP"
            target="_blank"
            rel="noreferrer"
            className="studio-btn sm"
            title="GitHub: hibobmaster/FLiTo_HIP"
          >
            <Github size={13}/>
            <span className="mono">hibobmaster/FLiTo_HIP</span>
          </a>
        </div>
      </header>

      {state ? (
        <FlitoWorkspace
          state={state}
          connected={connected}
          selected={selected}
          onSelect={setSelected}
          previewAsset={previewAsset}
          onPreviewAsset={setPreviewAsset}
          sourceAsset={sourceAsset}
          onSourceAsset={setSourceAsset}
          onCancel={handleCancel}
          refresh={refresh}
          onError={setError}
        />
      ) : (
        <div className="loading-screen">
          <LoaderCircle className="spin" size={26}/>
          <h1>连接 FLiTo_HIP 本地工作台</h1>
          <p>{connected ? '正在读取本地引擎状态…' : '等待本地服务响应…'}</p>
        </div>
      )}

      {error && (
        <div className="error-toast" role="alert">
          <AlertCircle size={17}/>
          <span>{error}</span>
          <button type="button" className="icon-btn" aria-label="关闭提示" onClick={() => setError('')}>
            <X size={16}/>
          </button>
        </div>
      )}
    </div>
  );
}
