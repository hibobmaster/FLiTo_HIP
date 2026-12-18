import { LoaderCircle, Pause, Play, RotateCcw, AlertCircle } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

interface Props {
  plyUrl?: string;
  spzUrl?: string;
  backdrop: 'studio' | 'dark' | 'light';
  title?: string;
}

interface ParsedSplats {
  count: number;
  totalCount: number;
  positions: Float32Array;  // 3 * count (Y-up)
  covA: Float32Array;       // 4 * count (c00, c01, c02, c11)
  covB: Float32Array;       // 4 * count (c12, c22, 0, 0)
  colors: Uint8Array;       // 4 * count (dc_r, dc_g, dc_b, alpha)
  shRest: Uint8Array | null; // 48 * count (15*3 quantized u8 SH coeffs + 3 pad bytes, 128=0, /128)
}

const SH_C0 = 0.28209479177387814;
const SQRT1_2 = 0.7071067811865475;
const MIN_ALPHA_U8 = 6; // skip nearly invisible splats (<2.4% opacity) for crisp 60fps interaction

function computeCovariance3D(
  qx: number, qy: number, qz: number, qw: number,
  sx: number, sy: number, sz: number,
  outA: Float32Array, outB: Float32Array, idx: number,
) {
  // Left-multiply by Rx(-pi/2): q_rot = (s, -s, 0, 0) where s = sqrt(0.5)
  const w = SQRT1_2 * (qw + qx);
  const x = SQRT1_2 * (qx - qw);
  const y = SQRT1_2 * (qy + qz);
  const z = SQRT1_2 * (qz - qy);
  const inv = 1.0 / (Math.hypot(w, x, y, z) || 1.0);
  const nw = w * inv, nx = x * inv, ny = y * inv, nz = z * inv;

  const r00 = (1 - 2 * (ny * ny + nz * nz)) * sx;
  const r01 = (2 * (nx * ny - nw * nz)) * sy;
  const r02 = (2 * (nx * nz + nw * ny)) * sz;
  const r10 = (2 * (nx * ny + nw * nz)) * sx;
  const r11 = (1 - 2 * (nx * nx + nz * nz)) * sy;
  const r12 = (2 * (ny * nz - nw * nx)) * sz;
  const r20 = (2 * (nx * nz - nw * ny)) * sx;
  const r21 = (2 * (ny * nz + nw * nx)) * sy;
  const r22 = (1 - 2 * (nx * nx + ny * ny)) * sz;

  const o = idx * 4;
  outA[o + 0] = r00 * r00 + r01 * r01 + r02 * r02;
  outA[o + 1] = r00 * r10 + r01 * r11 + r02 * r12;
  outA[o + 2] = r00 * r20 + r01 * r21 + r02 * r22;
  outA[o + 3] = r10 * r10 + r11 * r11 + r12 * r12;
  outB[o + 0] = r10 * r20 + r11 * r21 + r12 * r22;
  outB[o + 1] = r20 * r20 + r21 * r21 + r22 * r22;
  outB[o + 2] = 0;
  outB[o + 3] = 0;
}

async function gunzipBuffer(buffer: ArrayBuffer): Promise<ArrayBuffer> {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Browser does not support DecompressionStream');
  }
  const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

async function parseSpz(buffer: ArrayBuffer): Promise<ParsedSplats> {
  const raw = await gunzipBuffer(buffer);
  const view = new DataView(raw);
  const bytes = new Uint8Array(raw);
  if (raw.byteLength < 16) throw new Error('SPZ 文件头无效。');
  const magic = view.getUint32(0, true);
  const version = view.getUint32(4, true);
  const n = view.getUint32(8, true);
  const shDegree = bytes[12];
  const fracBits = bytes[13];
  if (magic !== 0x5053474e || (version !== 2 && version !== 3)) {
    throw new Error('不支持的 SPZ 格式版本。');
  }
  const posScale = 1 / (1 << fracBits);
  const posOff = 16;
  const alphaOff = posOff + n * 9;
  const colorOff = alphaOff + n;
  const scaleOff = colorOff + n * 3;
  const rotOff = scaleOff + n * 3;
  const rotBytes = version === 3 ? 4 : 3;
  const shOff = rotOff + n * rotBytes;
  const shDim = shDegree === 3 ? 15 : shDegree === 2 ? 8 : shDegree === 1 ? 3 : 0;
  const hasSh = shDim > 0 && shOff + n * shDim * 3 <= raw.byteLength;
  if (rotOff + n * rotBytes > raw.byteLength) {
    throw new Error('SPZ 数据长度不完整。');
  }

  let kept = 0;
  for (let i = 0; i < n; i++) {
    if (bytes[alphaOff + i] >= MIN_ALPHA_U8) kept++;
  }
  if (kept === 0) kept = n;
  const filterAlpha = kept !== n;

  const positions = new Float32Array(kept * 3);
  const covA = new Float32Array(kept * 4);
  const covB = new Float32Array(kept * 4);
  const colors = new Uint8Array(kept * 4);
  const shRest = hasSh ? new Uint8Array(kept * 48) : null;
  if (shRest) shRest.fill(128);

  const signExtend24 = (b0: number, b1: number, b2: number) => {
    let v = b0 | (b1 << 8) | (b2 << 16);
    if (v & 0x800000) v |= ~0xffffff;
    return v;
  };

  let out = 0;
  for (let i = 0; i < n; i++) {
    const a8 = bytes[alphaOff + i];
    if (filterAlpha && a8 < MIN_ALPHA_U8) continue;

    const po = posOff + i * 9;
    const xL = signExtend24(bytes[po], bytes[po + 1], bytes[po + 2]) * posScale;
    const yL = signExtend24(bytes[po + 3], bytes[po + 4], bytes[po + 5]) * posScale;
    const zL = signExtend24(bytes[po + 6], bytes[po + 7], bytes[po + 8]) * posScale;
    positions[out * 3 + 0] = xL;
    positions[out * 3 + 1] = zL;
    positions[out * 3 + 2] = -yL;

    const co = colorOff + i * 3;
    for (let c = 0; c < 3; c++) {
      const shDc = (bytes[co + c] / 255.0 - 0.5) / 0.15;
      const rgb = Math.max(0, Math.min(1, shDc * SH_C0 + 0.5));
      colors[out * 4 + c] = Math.round(rgb * 255);
    }
    colors[out * 4 + 3] = a8;

    const so = scaleOff + i * 3;
    const sx = Math.exp(bytes[so] / 16.0 - 10.0);
    const sy = Math.exp(bytes[so + 1] / 16.0 - 10.0);
    const sz = Math.exp(bytes[so + 2] / 16.0 - 10.0);

    let qx = 0, qy = 0, qz = 0, qw = 1;
    if (version === 3) {
      const packed = view.getUint32(rotOff + i * 4, true);
      const largest = (packed >>> 30) & 3;
      const q = [0, 0, 0, 0];
      let sumSq = 0;
      let shift = 0;
      for (let k = 0; k < 4; k++) {
        if (k === largest) continue;
        const field = (packed >>> shift) & 0x3ff;
        const mag = ((field & 0x1ff) / 511.0) * SQRT1_2;
        const neg = (field >>> 9) & 1;
        q[k] = neg ? -mag : mag;
        sumSq += q[k] * q[k];
        shift += 10;
      }
      q[largest] = Math.sqrt(Math.max(0, 1.0 - sumSq));
      qx = q[0]; qy = q[1]; qz = q[2]; qw = q[3];
    } else {
      const ro = rotOff + i * 3;
      qx = bytes[ro] / 127.5 - 1.0;
      qy = bytes[ro + 1] / 127.5 - 1.0;
      qz = bytes[ro + 2] / 127.5 - 1.0;
      qw = Math.sqrt(Math.max(0, 1 - qx * qx - qy * qy - qz * qz));
    }

    computeCovariance3D(qx, qy, qz, qw, sx, sy, sz, covA, covB, out);

    if (shRest) {
      const srcBase = shOff + i * shDim * 3;
      const dstBase = out * 48;
      const copyLen = Math.min(45, shDim * 3);
      for (let k = 0; k < copyLen; k++) {
        shRest[dstBase + k] = bytes[srcBase + k];
      }
    }
    out++;
  }
  return {count: out, totalCount: n, positions, covA, covB, colors, shRest};
}

function parsePly(buffer: ArrayBuffer): ParsedSplats {
  const bytes = new Uint8Array(buffer);
  const headerSlice = new TextDecoder('ascii').decode(bytes.subarray(0, Math.min(bytes.length, 8192)));
  const endMarker = 'end_header\n';
  const endIdx = headerSlice.indexOf(endMarker);
  if (endIdx < 0) throw new Error('PLY 文件头无效。');
  const headerText = headerSlice.slice(0, endIdx);
  const headerLen = endIdx + endMarker.length;

  let vertexCount = 0;
  const props: string[] = [];
  for (const line of headerText.split(/\r?\n/)) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] === 'element' && parts[1] === 'vertex') {
      vertexCount = Number(parts[2]);
    } else if (parts[0] === 'property' && parts[1] === 'float') {
      props.push(parts[2]);
    }
  }
  const stride = props.length;
  if (!vertexCount || stride < 14) throw new Error('PLY 顶点属性不完整。');
  const idxOf = (name: string) => props.indexOf(name);
  const ix = idxOf('x'), iy = idxOf('y'), iz = idxOf('z');
  const ir = idxOf('f_dc_0'), ig = idxOf('f_dc_1'), ib = idxOf('f_dc_2');
  const iop = idxOf('opacity');
  const is0 = idxOf('scale_0'), is1 = idxOf('scale_1'), is2 = idxOf('scale_2');
  const iq0 = idxOf('rot_0'), iq1 = idxOf('rot_1'), iq2 = idxOf('rot_2'), iq3 = idxOf('rot_3');
  const irest0 = idxOf('f_rest_0');
  const hasSh = irest0 >= 0 && idxOf('f_rest_44') >= 0;

  const floats = new Float32Array(buffer, headerLen, vertexCount * stride);
  let kept = 0;
  for (let i = 0; i < vertexCount; i++) {
    const op = 1 / (1 + Math.exp(-floats[i * stride + iop]));
    if (op * 255 >= MIN_ALPHA_U8) kept++;
  }
  if (kept === 0) kept = vertexCount;
  const filterAlpha = kept !== vertexCount;

  const positions = new Float32Array(kept * 3);
  const covA = new Float32Array(kept * 4);
  const covB = new Float32Array(kept * 4);
  const colors = new Uint8Array(kept * 4);
  const shRest = hasSh ? new Uint8Array(kept * 48) : null;
  if (shRest) shRest.fill(128);

  const qSh = (v: number) => Math.max(0, Math.min(255, Math.round(v * 128 + 128)));

  let out = 0;
  for (let i = 0; i < vertexCount; i++) {
    const base = i * stride;
    const op = 1 / (1 + Math.exp(-floats[base + iop]));
    const a8 = Math.max(0, Math.min(255, Math.round(op * 255)));
    if (filterAlpha && a8 < MIN_ALPHA_U8) continue;

    positions[out * 3 + 0] = floats[base + ix];
    positions[out * 3 + 1] = floats[base + iz];
    positions[out * 3 + 2] = -floats[base + iy];

    colors[out * 4 + 0] = Math.round(Math.max(0, Math.min(1, floats[base + ir] * SH_C0 + 0.5)) * 255);
    colors[out * 4 + 1] = Math.round(Math.max(0, Math.min(1, floats[base + ig] * SH_C0 + 0.5)) * 255);
    colors[out * 4 + 2] = Math.round(Math.max(0, Math.min(1, floats[base + ib] * SH_C0 + 0.5)) * 255);
    colors[out * 4 + 3] = a8;

    const sx = Math.exp(floats[base + is0]);
    const sy = Math.exp(floats[base + is1]);
    const sz = Math.exp(floats[base + is2]);
    computeCovariance3D(
      floats[base + iq1], floats[base + iq2], floats[base + iq3], floats[base + iq0],
      sx, sy, sz, covA, covB, out,
    );

    if (shRest) {
      const dstBase = out * 48;
      for (let k = 0; k < 15; k++) {
        shRest[dstBase + k * 3 + 0] = qSh(floats[base + irest0 + k]);
        shRest[dstBase + k * 3 + 1] = qSh(floats[base + irest0 + 15 + k]);
        shRest[dstBase + k * 3 + 2] = qSh(floats[base + irest0 + 30 + k]);
      }
    }
    out++;
  }
  return {count: out, totalCount: vertexCount, positions, covA, covB, colors, shRest};
}

const VERT_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

layout(location = 0) in vec2 a_quad;
layout(location = 1) in uint a_index;

uniform sampler2D u_pos;
uniform sampler2D u_covA;
uniform sampler2D u_covB;
uniform sampler2D u_color;
uniform usampler2D u_sh0;
uniform usampler2D u_sh1;
uniform usampler2D u_sh2;
uniform int u_hasSh;
uniform int u_texWidth;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_camPos;
uniform vec2 u_viewport;
uniform vec2 u_focal;

out vec4 v_color;
out vec2 v_coord;

float unpackByte(uvec4 w, int b) {
  uint word = (b < 4) ? w.x : (b < 8) ? w.y : (b < 12) ? w.z : w.w;
  uint shift = uint((b & 3) * 8);
  return (float((word >> shift) & 255u) - 128.0) * (1.0 / 128.0);
}

vec3 unpackSh(uvec4 s0, uvec4 s1, uvec4 s2, int k) {
  int base = k * 3;
  float r, g, b;
  if (base < 16) r = unpackByte(s0, base);
  else if (base < 32) r = unpackByte(s1, base - 16);
  else r = unpackByte(s2, base - 32);

  int b1 = base + 1;
  if (b1 < 16) g = unpackByte(s0, b1);
  else if (b1 < 32) g = unpackByte(s1, b1 - 16);
  else g = unpackByte(s2, b1 - 32);

  int b2 = base + 2;
  if (b2 < 16) b = unpackByte(s0, b2);
  else if (b2 < 32) b = unpackByte(s1, b2 - 16);
  else b = unpackByte(s2, b2 - 32);

  return vec3(r, g, b);
}

void main() {
  int idx = int(a_index);
  ivec2 uv = ivec2(idx % u_texWidth, idx / u_texWidth);

  vec4 col = texelFetch(u_color, uv, 0);
  if (col.a < 0.01) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec3 pos = texelFetch(u_pos, uv, 0).xyz;
  vec4 cam = u_view * vec4(pos, 1.0);
  float z = -cam.z;
  if (z < 0.05) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec4 clip = u_proj * cam;
  vec3 ndc = clip.xyz / clip.w;
  if (abs(ndc.x) > 1.35 || abs(ndc.y) > 1.35 || ndc.z < -1.0 || ndc.z > 1.0) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec4 cA = texelFetch(u_covA, uv, 0);
  vec2 cB = texelFetch(u_covB, uv, 0).xy;
  mat3 Vrk = mat3(
    cA.x, cA.y, cA.z,
    cA.y, cA.w, cB.x,
    cA.z, cB.x, cB.y
  );

  float limX = 1.3 * (0.5 * u_viewport.x / u_focal.x);
  float limY = 1.3 * (0.5 * u_viewport.y / u_focal.y);
  float tx = clamp(cam.x / z, -limX, limX) * z;
  float ty = clamp(cam.y / z, -limY, limY) * z;

  float fxz = u_focal.x / z;
  float fyz = u_focal.y / z;
  mat3 J = mat3(
    fxz, 0.0, 0.0,
    0.0, fyz, 0.0,
    fxz * tx / z, fyz * ty / z, 0.0
  );
  mat3 T = J * mat3(u_view);
  mat3 cov = T * Vrk * transpose(T);

  float a = cov[0][0] + 0.3;
  float b = cov[0][1];
  float c = cov[1][1] + 0.3;

  float det = a * c - b * b;
  if (det <= 0.0) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  float mid = 0.5 * (a + c);
  float rad = sqrt(max(0.01, mid * mid - det));
  float l1 = mid + rad;
  float l2 = max(0.1, mid - rad);

  vec2 v1 = (abs(b) > 1e-6 || a < c) ? normalize(vec2(b, l1 - a)) : vec2(1.0, 0.0);
  vec2 v2 = vec2(v1.y, -v1.x);

  float maxR = 256.0;
  vec2 axis1 = min(sqrt(l1) * 3.0, maxR) * v1;
  vec2 axis2 = min(sqrt(l2) * 3.0, maxR) * v2;

  vec2 pxOffset = a_quad.x * axis1 + a_quad.y * axis2;
  vec2 ndcOffset = pxOffset * (2.0 / u_viewport);

  vec3 rgb = col.rgb;
  if (u_hasSh != 0) {
    // Evaluate full SH degrees 1..3 in LiTo Z-up space: inverse Rx(-pi/2) maps (dx, dy, dz) -> (dx, -dz, dy)
    vec3 dirYup = normalize(pos - u_camPos);
    float x = dirYup.x;
    float y = -dirYup.z;
    float zL = dirYup.y;
    uvec4 s0 = texelFetch(u_sh0, uv, 0);
    uvec4 s1 = texelFetch(u_sh1, uv, 0);
    uvec4 s2 = texelFetch(u_sh2, uv, 0);

    rgb += 0.4886025119 * (
      -y * unpackSh(s0, s1, s2, 0) +
      zL * unpackSh(s0, s1, s2, 1) -
      x * unpackSh(s0, s1, s2, 2)
    );

    float xx = x * x, yy = y * y, zz = zL * zL;
    float xy = x * y, yz = y * zL, xz = x * zL;
    rgb += 1.0925484306 * xy * unpackSh(s0, s1, s2, 3)
         - 1.0925484306 * yz * unpackSh(s0, s1, s2, 4)
         + 0.3153915653 * (2.0 * zz - xx - yy) * unpackSh(s0, s1, s2, 5)
         - 1.0925484306 * xz * unpackSh(s0, s1, s2, 6)
         + 0.5462742153 * (xx - yy) * unpackSh(s0, s1, s2, 7);

    rgb += -0.5900435899 * y * (3.0 * xx - yy) * unpackSh(s0, s1, s2, 8)
         +  2.8906114426 * xy * zL * unpackSh(s0, s1, s2, 9)
         -  0.4570457995 * y * (4.0 * zz - xx - yy) * unpackSh(s0, s1, s2, 10)
         +  0.3731763326 * zL * (2.0 * zz - 3.0 * xx - 3.0 * yy) * unpackSh(s0, s1, s2, 11)
         -  0.4570457995 * x * (4.0 * zz - xx - yy) * unpackSh(s0, s1, s2, 12)
         +  1.4453057213 * zL * (xx - yy) * unpackSh(s0, s1, s2, 13)
         -  0.5900435899 * x * (xx - 3.0 * yy) * unpackSh(s0, s1, s2, 14);

    rgb = clamp(rgb, 0.0, 1.0);
  }

  v_color = vec4(rgb, col.a);
  v_coord = a_quad * 3.0;
  gl_Position = vec4(ndc.xy + ndcOffset, ndc.z, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;

in vec4 v_color;
in vec2 v_coord;
out vec4 fragColor;

void main() {
  float r2 = dot(v_coord, v_coord);
  if (r2 > 9.0) discard;
  float alpha = v_color.a * exp(-0.5 * r2);
  if (alpha < 0.004) discard;
  fragColor = vec4(v_color.rgb * alpha, alpha);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string) {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('WebGL2 shader creation failed');
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Shader error: ${log}`);
  }
  return shader;
}

function makePerspective(fovRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, (2 * far * near) * nf, 0,
  ]);
}

function makeLookAt(
  ex: number, ey: number, ez: number,
  tx: number, ty: number, tz: number,
): Float32Array {
  let zx = ex - tx, zy = ey - ty, zz = ez - tz;
  const zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;
  let xx = zz, xy = 0, xz = -zx;
  const xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * ex + xy * ey + xz * ez),
    -(yx * ex + yy * ey + yz * ez),
    -(zx * ex + zy * ey + zz * ez),
    1,
  ]);
}

const BACKDROP_COLORS: Record<Props['backdrop'], [number, number, number]> = {
  studio: [0.095, 0.102, 0.118],
  dark: [0.035, 0.037, 0.043],
  light: [0.94, 0.945, 0.955],
};

export function GaussianViewer({plyUrl, spzUrl, backdrop, title}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [stats, setStats] = useState<{rendered: number; total: number; format: string; sh: boolean} | null>(null);
  const [autoRotate, setAutoRotate] = useState(true);

  const cameraRef = useRef({
    azimuth: 0.0,
    elevation: 0.14,
    radius: 2.35,
    target: [0, 0, 0] as [number, number, number],
  });
  const autoRotateRef = useRef(autoRotate);
  autoRotateRef.current = autoRotate;
  const backdropRef = useRef(backdrop);
  backdropRef.current = backdrop;
  const dirtyRef = useRef(true);

  const resetCamera = () => {
    cameraRef.current = {azimuth: 0.0, elevation: 0.14, radius: 2.35, target: [0, 0, 0]};
    dirtyRef.current = true;
  };

  useEffect(() => {
    dirtyRef.current = true;
  }, [backdrop]);

  useEffect(() => {
    if (!plyUrl && !spzUrl) {
      setStats(null);
      setError('');
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) return;
    const gl = canvas.getContext('webgl2', {antialias: false, alpha: false, depth: false, preserveDrawingBuffer: false});
    if (!gl) {
      setError('当前浏览器未启用 WebGL2，无法实时预览 3D 高斯模型（仍可下载 PLY / SPZ 文件）。');
      return;
    }

    const controller = new AbortController();
    let disposed = false;
    let rafId = 0;

    let program: WebGLProgram | null = null;
    let vao: WebGLVertexArrayObject | null = null;
    let quadBuf: WebGLBuffer | null = null;
    let indexBuf: WebGLBuffer | null = null;
    const textures: WebGLTexture[] = [];

    const cleanupGL = () => {
      if (rafId) cancelAnimationFrame(rafId);
      textures.forEach(t => gl.deleteTexture(t));
      textures.length = 0;
      if (quadBuf) gl.deleteBuffer(quadBuf);
      if (indexBuf) gl.deleteBuffer(indexBuf);
      if (vao) gl.deleteVertexArray(vao);
      if (program) gl.deleteProgram(program);
    };

    const loadAndRun = async () => {
      setLoading(true);
      setError('');
      setStats(null);
      resetCamera();

      try {
        let splats: ParsedSplats | null = null;
        let formatLabel = 'SPZ';

        if (spzUrl && typeof DecompressionStream !== 'undefined') {
          try {
            const res = await fetch(spzUrl, {signal: controller.signal, cache: 'force-cache'});
            if (res.ok) {
              splats = await parseSpz(await res.arrayBuffer());
            }
          } catch {
            if (controller.signal.aborted) return;
          }
        }
        if (!splats && plyUrl) {
          formatLabel = 'PLY';
          const res = await fetch(plyUrl, {signal: controller.signal, cache: 'force-cache'});
          if (!res.ok) throw new Error('无法下载 3D 高斯文件。');
          splats = parsePly(await res.arrayBuffer());
        }
        if (!splats || disposed) return;

        setStats({rendered: splats.count, total: splats.totalCount, format: formatLabel, sh: !!splats.shRest});
        setLoading(false);

        const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
        const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
        program = gl.createProgram()!;
        gl.attachShader(program, vs);
        gl.attachShader(program, fs);
        gl.linkProgram(program);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
          throw new Error(gl.getProgramInfoLog(program) || 'WebGL2 program link failed');
        }

        const texWidth = 2048;
        const texHeight = Math.max(1, Math.ceil(splats.count / texWidth));
        const padded = texWidth * texHeight;

        const uploadTex = (
          internalFormat: number, format: number, type: number, data: ArrayBufferView,
        ) => {
          const tex = gl.createTexture()!;
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, texWidth, texHeight, 0, format, type, data);
          textures.push(tex);
          return tex;
        };

        const posData = new Float32Array(padded * 4);
        for (let i = 0; i < splats.count; i++) {
          posData[i * 4 + 0] = splats.positions[i * 3 + 0];
          posData[i * 4 + 1] = splats.positions[i * 3 + 1];
          posData[i * 4 + 2] = splats.positions[i * 3 + 2];
          posData[i * 4 + 3] = 1;
        }
        const covAData = new Float32Array(padded * 4);
        covAData.set(splats.covA);
        const covBData = new Float32Array(padded * 4);
        covBData.set(splats.covB);
        const colorData = new Uint8Array(padded * 4);
        colorData.set(splats.colors);

        const posTex = uploadTex(gl.RGBA32F, gl.RGBA, gl.FLOAT, posData);
        const covATex = uploadTex(gl.RGBA32F, gl.RGBA, gl.FLOAT, covAData);
        const covBTex = uploadTex(gl.RGBA32F, gl.RGBA, gl.FLOAT, covBData);
        const colorTex = uploadTex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, colorData);

        const sh0Bytes = new Uint8Array(padded * 16);
        const sh1Bytes = new Uint8Array(padded * 16);
        const sh2Bytes = new Uint8Array(padded * 16);
        sh0Bytes.fill(128); sh1Bytes.fill(128); sh2Bytes.fill(128);
        if (splats.shRest) {
          const src = splats.shRest;
          for (let i = 0; i < splats.count; i++) {
            const s = i * 48;
            const d = i * 16;
            sh0Bytes.set(src.subarray(s, s + 16), d);
            sh1Bytes.set(src.subarray(s + 16, s + 32), d);
            sh2Bytes.set(src.subarray(s + 32, s + 48), d);
          }
        }
        const sh0Tex = uploadTex(gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, new Uint32Array(sh0Bytes.buffer));
        const sh1Tex = uploadTex(gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, new Uint32Array(sh1Bytes.buffer));
        const sh2Tex = uploadTex(gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, new Uint32Array(sh2Bytes.buffer));

        vao = gl.createVertexArray()!;
        gl.bindVertexArray(vao);

        quadBuf = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

        const N = splats.count;
        const sortedIndices = new Uint32Array(N);
        for (let i = 0; i < N; i++) sortedIndices[i] = i;

        indexBuf = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, indexBuf);
        gl.bufferData(gl.ARRAY_BUFFER, sortedIndices, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
        gl.vertexAttribDivisor(1, 1);

        gl.useProgram(program);
        gl.uniform1i(gl.getUniformLocation(program, 'u_pos'), 0);
        gl.uniform1i(gl.getUniformLocation(program, 'u_covA'), 1);
        gl.uniform1i(gl.getUniformLocation(program, 'u_covB'), 2);
        gl.uniform1i(gl.getUniformLocation(program, 'u_color'), 3);
        gl.uniform1i(gl.getUniformLocation(program, 'u_sh0'), 4);
        gl.uniform1i(gl.getUniformLocation(program, 'u_sh1'), 5);
        gl.uniform1i(gl.getUniformLocation(program, 'u_sh2'), 6);
        gl.uniform1i(gl.getUniformLocation(program, 'u_hasSh'), splats.shRest ? 1 : 0);
        gl.uniform1i(gl.getUniformLocation(program, 'u_texWidth'), texWidth);

        const locView = gl.getUniformLocation(program, 'u_view');
        const locProj = gl.getUniformLocation(program, 'u_proj');
        const locCamPos = gl.getUniformLocation(program, 'u_camPos');
        const locViewport = gl.getUniformLocation(program, 'u_viewport');
        const locFocal = gl.getUniformLocation(program, 'u_focal');

        const BUCKETS = 65536;
        const counts = new Uint32Array(BUCKETS);
        const keys = new Uint16Array(N);
        const depths = new Float32Array(N);
        const positions = splats.positions;

        let lastDirX = 99, lastDirY = 99, lastDirZ = 99;
        let lastTime = performance.now();

        const sortSplats = (vx: number, vy: number, vz: number) => {
          let minD = Infinity;
          let maxD = -Infinity;
          for (let i = 0; i < N; i++) {
            const o = i * 3;
            const d = positions[o] * vx + positions[o + 1] * vy + positions[o + 2] * vz;
            depths[i] = d;
            if (d < minD) minD = d;
            if (d > maxD) maxD = d;
          }
          const span = maxD - minD;
          const invSpan = span > 1e-6 ? 65535.0 / span : 0.0;
          counts.fill(0);
          for (let i = 0; i < N; i++) {
            const b = ((depths[i] - minD) * invSpan) | 0;
            keys[i] = b;
            counts[b]++;
          }
          let sum = 0;
          for (let b = 0; b < BUCKETS; b++) {
            const c = counts[b];
            counts[b] = sum;
            sum += c;
          }
          for (let i = 0; i < N; i++) {
            sortedIndices[counts[keys[i]]++] = i;
          }
          gl.bindBuffer(gl.ARRAY_BUFFER, indexBuf);
          gl.bufferSubData(gl.ARRAY_BUFFER, 0, sortedIndices);
        };

        const render = (now: number) => {
          if (disposed) return;
          rafId = requestAnimationFrame(render);
          const dt = Math.min(0.05, (now - lastTime) / 1000);
          lastTime = now;

          if (autoRotateRef.current) {
            cameraRef.current.azimuth += dt * 0.42;
            dirtyRef.current = true;
          }

          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
          const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
          if (canvas.width !== w || canvas.height !== h) {
            canvas.width = w;
            canvas.height = h;
            dirtyRef.current = true;
          }

          if (!dirtyRef.current) return;
          dirtyRef.current = false;

          const {azimuth, elevation, radius, target} = cameraRef.current;
          const ce = Math.cos(elevation);
          const ex = target[0] + radius * ce * Math.cos(azimuth);
          const ey = target[1] + radius * Math.sin(elevation);
          const ez = target[2] + radius * ce * Math.sin(azimuth);

          const view = makeLookAt(ex, ey, ez, target[0], target[1], target[2]);
          const fov = (48 * Math.PI) / 180;
          const proj = makePerspective(fov, w / h, 0.05, 50.0);

          const dirX = view[2], dirY = view[6], dirZ = view[10];
          const dotChange = dirX * lastDirX + dirY * lastDirY + dirZ * lastDirZ;
          if (dotChange < 0.99995) {
            sortSplats(dirX, dirY, dirZ);
            lastDirX = dirX; lastDirY = dirY; lastDirZ = dirZ;
          }

          const bg = BACKDROP_COLORS[backdropRef.current];
          gl.viewport(0, 0, w, h);
          gl.clearColor(bg[0], bg[1], bg[2], 1.0);
          gl.clear(gl.COLOR_BUFFER_BIT);

          gl.disable(gl.DEPTH_TEST);
          gl.enable(gl.BLEND);
          gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

          gl.useProgram(program);
          gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, posTex);
          gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, covATex);
          gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, covBTex);
          gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, colorTex);
          gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, sh0Tex);
          gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, sh1Tex);
          gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, sh2Tex);

          gl.uniformMatrix4fv(locView, false, view);
          gl.uniformMatrix4fv(locProj, false, proj);
          gl.uniform3f(locCamPos, ex, ey, ez);
          gl.uniform2f(locViewport, w, h);
          gl.uniform2f(locFocal, 0.5 * w * proj[0], 0.5 * h * proj[5]);

          gl.bindVertexArray(vao);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, N);
        };

        dirtyRef.current = true;
        rafId = requestAnimationFrame(render);
      } catch (err) {
        if (!controller.signal.aborted && !disposed) {
          setError(err instanceof Error ? err.message : '加载 3D 高斯模型失败。');
          setLoading(false);
        }
      }
    };

    void loadAndRun();

    let dragMode: 'none' | 'orbit' | 'pan' = 'none';
    let lastX = 0;
    let lastY = 0;

    const onPointerDown = (event: PointerEvent) => {
      canvas.setPointerCapture(event.pointerId);
      dragMode = (event.button === 2 || event.shiftKey) ? 'pan' : 'orbit';
      lastX = event.clientX;
      lastY = event.clientY;
      setAutoRotate(false);
    };

    const onPointerMove = (event: PointerEvent) => {
      if (dragMode === 'none') return;
      const dx = event.clientX - lastX;
      const dy = event.clientY - lastY;
      lastX = event.clientX;
      lastY = event.clientY;
      const cam = cameraRef.current;
      if (dragMode === 'orbit') {
        cam.azimuth += dx * 0.007;
        cam.elevation = Math.max(-1.45, Math.min(1.45, cam.elevation + dy * 0.007));
      } else {
        const scale = cam.radius * 0.0018;
        const sa = Math.sin(cam.azimuth), ca = Math.cos(cam.azimuth);
        cam.target[0] += (-dx * (-sa)) * scale;
        cam.target[2] += (-dx * ca) * scale;
        cam.target[1] += dy * scale;
      }
      dirtyRef.current = true;
    };

    const onPointerUp = (event: PointerEvent) => {
      if (canvas.hasPointerCapture(event.pointerId)) {
        canvas.releasePointerCapture(event.pointerId);
      }
      dragMode = 'none';
    };

    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const cam = cameraRef.current;
      cam.radius = Math.max(0.65, Math.min(7.5, cam.radius * Math.exp(event.deltaY * 0.0011)));
      dirtyRef.current = true;
    };

    const onContext = (event: MouseEvent) => event.preventDefault();

    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', onPointerUp);
    canvas.addEventListener('wheel', onWheel, {passive: false});
    canvas.addEventListener('contextmenu', onContext);

    return () => {
      disposed = true;
      controller.abort();
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('pointercancel', onPointerUp);
      canvas.removeEventListener('wheel', onWheel);
      canvas.removeEventListener('contextmenu', onContext);
      cleanupGL();
    };
  }, [plyUrl, spzUrl]);

  return (
    <div className={`gaussian-viewer bg-3d-${backdrop}`}>
      <canvas
        ref={canvasRef}
        className="gaussian-canvas"
        aria-label={title ? `3D 高斯模型预览：${title}` : '3D 高斯模型交互视图'}
      />

      {loading && (
        <div className="gaussian-overlay">
          <LoaderCircle size={26} className="spin"/>
          <span>正在加载 3D 高斯点云…</span>
        </div>
      )}

      {error && (
        <div className="gaussian-overlay error">
          <AlertCircle size={24}/>
          <span>{error}</span>
        </div>
      )}

      <div className="gaussian-hud-bottom">
        <div className="gaussian-hint mono">
          {stats ? `${stats.rendered.toLocaleString()} / ${stats.total.toLocaleString()} 高斯 · ${stats.format}${stats.sh ? ' · SH3' : ''}` : '左键旋转 · Shift/右键平移 · 滚轮缩放'}
        </div>
        <div className="gaussian-controls">
          <button
            type="button"
            className="studio-btn sm"
            onClick={() => setAutoRotate(value => !value)}
            title={autoRotate ? '暂停自动旋转' : '开启自动旋转'}
          >
            {autoRotate ? <Pause size={13}/> : <Play size={13}/>}
            <span>{autoRotate ? '暂停旋转' : '自动旋转'}</span>
          </button>
          <button
            type="button"
            className="studio-btn sm"
            onClick={resetCamera}
            title="重置视角"
          >
            <RotateCcw size={13}/>
            <span>重置视角</span>
          </button>
        </div>
      </div>
    </div>
  );
}
