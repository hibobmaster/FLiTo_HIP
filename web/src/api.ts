import type { Asset, FlitoJob, LibraryPage, Snapshot, SubjectSelection } from './types';

async function parseJson<T>(res: Response): Promise<T> {
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || '请求失败，请重试。');
  return data as T;
}

export const getSnapshot = (signal?: AbortSignal) =>
  fetch('/api/state', {signal, cache: 'no-store'}).then(parseJson<Snapshot>);

export const uploadImage = (file: File) =>
  fetch('/api/assets', {
    method: 'POST',
    headers: {
      'Content-Type': file.type || 'application/octet-stream',
      'X-Filename': encodeURIComponent(file.name),
    },
    body: file,
  }).then(parseJson<Asset>);

export const getLibrary = (page: number, mediaType: 'image' | '3d', query = '', signal?: AbortSignal) =>
  fetch(`/api/library?${new URLSearchParams({page: String(page), media_type: mediaType, limit: '60', q: query})}`, {
    signal,
    cache: 'no-store',
  }).then(parseJson<LibraryPage>);

export const getFlitoLibrary = (page: number, signal?: AbortSignal) =>
  fetch(`/api/3d/library?limit=100&page=${page}`, {signal, cache: 'no-store'}).then(parseJson<LibraryPage>);

export const getFlitoAssetContext = async (assetId: string, signal?: AbortSignal) => {
  const res = await fetch(`/api/3d/library/${encodeURIComponent(assetId)}/context`, {signal, cache: 'no-store'});
  if (res.status === 404) return null;
  return parseJson<{asset: Asset; job: FlitoJob | null; input_asset: Asset | null}>(res);
};

export const submitFlitoJob = (params: Record<string, unknown>) =>
  fetch('/api/3d/jobs', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(params),
  }).then(parseJson<FlitoJob>);

export const cancelJob = (id: string) =>
  fetch(`/api/jobs/${encodeURIComponent(id)}/cancel`, {method: 'POST'}).then(parseJson<FlitoJob>);

export const renameAsset = (id: string, name: string) =>
  fetch(`/api/assets/${encodeURIComponent(id)}/rename`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name}),
  }).then(parseJson<Asset>);

export const deleteAsset = (id: string) =>
  fetch(`/api/assets/${encodeURIComponent(id)}/delete`, {method: 'POST'}).then(parseJson<{deleted: string}>);

export const previewFlitoSegment = async (
  inputId: string,
  removeBg: boolean,
  subjectSelection: SubjectSelection | null,
  signal?: AbortSignal,
) => {
  const res = await fetch('/api/3d/segment', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      input_id: inputId,
      remove_bg: removeBg,
      subject_selection: subjectSelection,
    }),
    signal,
  });
  if (!res.ok) {
    let msg = '主体抠图预览失败，请重试。';
    try {
      const data = await res.json();
      if (data?.error) msg = data.error;
    } catch {}
    throw new Error(msg);
  }
  const metricsHeader = res.headers.get('X-Flito-Segment-Metrics');
  let metrics: Record<string, unknown> = {};
  if (metricsHeader) {
    try { metrics = JSON.parse(metricsHeader); } catch {}
  }
  const blob = await res.blob();
  return {blob, metrics};
};
