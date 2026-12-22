/**
 * Zero-dependency WebGL2 + WebXR 2-Layer 6DoF 360° Photo Gallery Viewer
 *
 * Renders:
 *  - Layer 1: Full 360° continuous background shell (LaMa-inpainted behind foreground occluders)
 *  - Layer 0 Pass 2A: Opaque foreground core (alpha >= 0.90) with hardware Z-write + cliff removal
 *  - Layer 0 Pass 2B: Soft ViTMatte hair/silhouette fringes (0.02 < alpha < 0.90)
 *  - Optional subtle floating 3D VR toast when changing photos inside Quest 3
 */

const VS_SCENE = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;
layout(location = 2) in float aNormDepth;

uniform mat4 uProj;
uniform mat4 uView;
uniform vec3 uSceneOffset;

out vec2 vUv;
out float vNormDepth;

void main() {
  vUv = aUv;
  vNormDepth = aNormDepth;
  vec3 worldPos = aPos + uSceneOffset;
  gl_Position = uProj * uView * vec4(worldPos, 1.0);
}
`;

const FS_SCENE = `#version 300 es
precision highp float;

in vec2 vUv;
in float vNormDepth;

uniform sampler2D uColorTex;
uniform sampler2D uAlphaTex;
uniform int uPassMode;      // 0=BG opaque, 1=FG opaque core, 2=FG soft fringe, 3=Depth heatmap
uniform float uVignette;    // 0..1 comfort fade when leaning past head-box

out vec4 fragColor;

vec3 turboColormap(float x) {
  x = clamp(x, 0.0, 1.0);
  // Warm near -> cool far (inverted normDepth so near = bright warm, far = deep blue)
  float t = 1.0 - x;
  vec3 r = vec3(0.1357, 4.6154, -42.6603);
  vec3 g = vec3(0.0914, 2.2641, -14.0268);
  vec3 b = vec3(0.1067, 12.6419, -60.5820);
  vec3 c = vec3(
    clamp(0.13 + 1.6 * t - 0.65 * t * t, 0.0, 1.0),
    clamp(sin(3.14159 * t) * 0.95, 0.0, 1.0),
    clamp(0.95 - 1.15 * t + 0.25 * t * t, 0.0, 1.0)
  );
  return mix(c, vec3(1.0, 0.96, 0.8), smoothstep(0.85, 1.0, t)) + 0.0 * (r + g + b);
}

void main() {
  if (uPassMode == 3) {
    vec3 col = turboColormap(vNormDepth) * (1.0 - 0.72 * uVignette);
    fragColor = vec4(col, 1.0);
    return;
  }

  vec3 rgb = texture(uColorTex, vUv).rgb;
  float alpha = 1.0;

  if (uPassMode == 1) {
    alpha = texture(uAlphaTex, vUv).r;
    if (alpha < 0.90) discard;
    alpha = 1.0;
  } else if (uPassMode == 2) {
    alpha = texture(uAlphaTex, vUv).r;
    if (alpha <= 0.02 || alpha >= 0.90) discard;
  }

  rgb *= (1.0 - 0.72 * uVignette);
  fragColor = vec4(rgb, alpha);
}
`;

const VS_HUD = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;

uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;

out vec2 vUv;

void main() {
  vUv = aUv;
  gl_Position = uProj * uView * uModel * vec4(aPos, 1.0);
}
`;

const FS_HUD = `#version 300 es
precision highp float;

in vec2 vUv;
uniform sampler2D uHudTex;
uniform float uOpacity;
out vec4 fragColor;

void main() {
  vec4 c = texture(uHudTex, vUv);
  if (c.a * uOpacity < 0.01) discard;
  fragColor = vec4(c.rgb, c.a * uOpacity);
}
`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error(`Shader compile error: ${gl.getShaderInfoLog(sh)}`);
  }
  return sh;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const prog = gl.createProgram();
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(`Program link error: ${gl.getProgramInfoLog(prog)}`);
  }
  return prog;
}

function mat4Perspective(fovYRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function mat4ViewFromCamera(pos, yaw, pitch) {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);

  // World-to-camera rotation = Rx(-pitch) * Ry(-yaw)
  const r00 = cy;
  const r01 = 0;
  const r02 = -sy;
  const r10 = sy * sp;
  const r11 = cp;
  const r12 = cy * sp;
  const r20 = sy * cp;
  const r21 = -sp;
  const r22 = cy * cp;

  const tx = -(r00 * pos[0] + r01 * pos[1] + r02 * pos[2]);
  const ty = -(r10 * pos[0] + r11 * pos[1] + r12 * pos[2]);
  const tz = -(r20 * pos[0] + r21 * pos[1] + r22 * pos[2]);

  return new Float32Array([
    r00, r10, r20, 0,
    r01, r11, r21, 0,
    r02, r12, r22, 0,
    tx, ty, tz, 1,
  ]);
}

function mat4HudBillboard(headPos, yawRad) {
  // Position subtle HUD 1.6 m forward & 0.72 m down along gaze yaw
  const dist = 1.65;
  const pitchTilt = -0.32;
  const cy = Math.cos(yawRad);
  const sy = Math.sin(yawRad);
  const cp = Math.cos(pitchTilt);
  const sp = Math.sin(pitchTilt);

  const px = headPos[0] - sy * dist;
  const py = headPos[1] - 0.68;
  const pz = headPos[2] - cy * dist;

  // Rotation Ry(yaw) * Rx(pitchTilt) so quad faces the user
  return new Float32Array([
    cy, 0, -sy, 0,
    sy * sp, cp, cy * sp, 0,
    sy * cp, -sp, cy * cp, 0,
    px, py, pz, 1,
  ]);
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / Math.max(edge1 - edge0, 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Build an indexed WebGL2 spherical displacement mesh with seamless ±180° UV wrap column
 * and automatic discontinuity-triangle dropping on Layer 0.
 */
function buildSphericalMesh(gl, depthU16, mw, mh, logMin, logMax, activeMaskU8 = null, cliffLogThresh = 0) {
  const cols = mw + 1;
  const vertCount = mh * cols;
  // Interleaved [x, y, z, u, v, normDepth] (6 floats per vertex)
  const verts = new Float32Array(vertCount * 6);
  const logGrid = new Float32Array(vertCount);
  const logSpan = Math.max(logMax - logMin, 1e-6);

  const cosPhiArr = new Float32Array(mh);
  const sinPhiArr = new Float32Array(mh);
  for (let i = 0; i < mh; i++) {
    const v = i / (mh - 1);
    const phi = (0.5 - v) * Math.PI;
    cosPhiArr[i] = Math.cos(phi);
    sinPhiArr[i] = Math.sin(phi);
  }

  const sinThetaArr = new Float32Array(cols);
  const cosThetaArr = new Float32Array(cols);
  for (let j = 0; j < cols; j++) {
    const u = j / mw;
    const theta = (u - 0.5) * 2.0 * Math.PI;
    sinThetaArr[j] = Math.sin(theta);
    cosThetaArr[j] = Math.cos(theta);
  }

  let off = 0;
  for (let i = 0; i < mh; i++) {
    const v = i / (mh - 1);
    const cosPhi = cosPhiArr[i];
    const sinPhi = sinPhiArr[i];
    const rowBase = i * mw;
    const vRowBase = i * cols;

    for (let j = 0; j < cols; j++) {
      const srcJ = j === mw ? 0 : j;
      const normD = depthU16[rowBase + srcJ] / 65535.0;
      const logD = logMin + normD * logSpan;
      const r = Math.exp(logD);
      logGrid[vRowBase + j] = logD;

      verts[off++] = r * cosPhi * sinThetaArr[j];
      verts[off++] = r * sinPhi;
      verts[off++] = -r * cosPhi * cosThetaArr[j];
      verts[off++] = j / mw;
      verts[off++] = v;
      verts[off++] = normD;
    }
  }

  const maxIndices = (mh - 1) * mw * 6;
  const indices = new Uint32Array(maxIndices);
  let idxCount = 0;
  const checkCliff = cliffLogThresh > 0;

  for (let i = 0; i < mh - 1; i++) {
    const r0 = i * cols;
    const r1 = (i + 1) * cols;
    const m0 = i * mw;
    const m1 = (i + 1) * mw;

    for (let j = 0; j < mw; j++) {
      const jNextMask = j + 1 === mw ? 0 : j + 1;
      if (activeMaskU8 !== null) {
        if (
          activeMaskU8[m0 + j] === 0 &&
          activeMaskU8[m0 + jNextMask] === 0 &&
          activeMaskU8[m1 + j] === 0 &&
          activeMaskU8[m1 + jNextMask] === 0
        ) {
          continue;
        }
      }

      const tl = r0 + j;
      const tr = r0 + j + 1;
      const bl = r1 + j;
      const br = r1 + j + 1;

      if (!checkCliff) {
        indices[idxCount++] = tl;
        indices[idxCount++] = bl;
        indices[idxCount++] = tr;
        indices[idxCount++] = tr;
        indices[idxCount++] = bl;
        indices[idxCount++] = br;
      } else {
        const dTL = logGrid[tl];
        const dTR = logGrid[tr];
        const dBL = logGrid[bl];
        const dBR = logGrid[br];

        const mx1 = Math.max(dTL, dBL, dTR);
        const mn1 = Math.min(dTL, dBL, dTR);
        if (mx1 - mn1 <= cliffLogThresh) {
          indices[idxCount++] = tl;
          indices[idxCount++] = bl;
          indices[idxCount++] = tr;
        }

        const mx2 = Math.max(dTR, dBL, dBR);
        const mn2 = Math.min(dTR, dBL, dBR);
        if (mx2 - mn2 <= cliffLogThresh) {
          indices[idxCount++] = tr;
          indices[idxCount++] = bl;
          indices[idxCount++] = br;
        }
      }
    }
  }

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

  const stride = 6 * 4;
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 2, gl.FLOAT, false, stride, 3 * 4);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 1, gl.FLOAT, false, stride, 5 * 4);

  const ibo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices.subarray(0, idxCount), gl.STATIC_DRAW);

  gl.bindVertexArray(null);
  return { vao, vbo, ibo, indexCount: idxCount };
}

function disposeMesh(gl, mesh) {
  if (!mesh) return;
  gl.deleteVertexArray(mesh.vao);
  gl.deleteBuffer(mesh.vbo);
  gl.deleteBuffer(mesh.ibo);
}

async function loadTexture(gl, url, { maxTexSize, isAlpha = false }) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url}: ${resp.status}`);
  const blob = await resp.blob();

  let bitmap = await createImageBitmap(blob);
  if (bitmap.width > maxTexSize || bitmap.height > maxTexSize) {
    const scale = Math.min(maxTexSize / bitmap.width, maxTexSize / bitmap.height);
    const rw = Math.max(256, Math.round(bitmap.width * scale));
    const rh = Math.max(128, Math.round(bitmap.height * scale));
    bitmap.close();
    bitmap = await createImageBitmap(blob, { resizeWidth: rw, resizeHeight: rh, resizeQuality: "high" });
  }

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

  const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
  if (aniso) {
    const maxAniso = Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 4);
    gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
  }

  if (isAlpha) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, bitmap);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
  }
  gl.generateMipmap(gl.TEXTURE_2D);
  bitmap.close();
  return tex;
}

class VrHudOverlay {
  constructor(gl) {
    this.gl = gl;
    this.prog = linkProgram(gl, VS_HUD, FS_HUD);
    this.uProj = gl.getUniformLocation(this.prog, "uProj");
    this.uView = gl.getUniformLocation(this.prog, "uView");
    this.uModel = gl.getUniformLocation(this.prog, "uModel");
    this.uHudTex = gl.getUniformLocation(this.prog, "uHudTex");
    this.uOpacity = gl.getUniformLocation(this.prog, "uOpacity");

    this.canvas = document.createElement("canvas");
    this.canvas.width = 768;
    this.canvas.height = 128;
    this.ctx = this.canvas.getContext("2d");

    this.tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    const hw = 0.56;
    const hh = 0.095;
    const quad = new Float32Array([
      -hw,  hh, 0, 0, 0,
      -hw, -hh, 0, 0, 1,
       hw,  hh, 0, 1, 0,
       hw, -hh, 0, 1, 1,
    ]);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, quad, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 5 * 4, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 5 * 4, 3 * 4);
    gl.bindVertexArray(null);

    this.visibleUntilMs = 0;
  }

  showMessage(line1, line2 = "", durationMs = 3600) {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "rgba(12, 16, 24, 0.86)";
    ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.roundRect(8, 8, w - 16, h - 16, 24);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#f5f7fc";
    ctx.font = "600 30px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(line1, w / 2, line2 ? 46 : h / 2, w - 56);

    if (line2) {
      ctx.fillStyle = "#a8b4ca";
      ctx.font = "500 21px system-ui, sans-serif";
      ctx.fillText(line2, w / 2, 86, w - 56);
    }

    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.canvas);
    this.visibleUntilMs = performance.now() + durationMs;
  }

  draw(proj, view, headPos, yawRad, nowMs) {
    const rem = this.visibleUntilMs - nowMs;
    if (rem <= 0) return;
    const opacity = clamp(rem / 600, 0, 1);

    const gl = this.gl;
    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(this.uProj, false, proj);
    gl.uniformMatrix4fv(this.uView, false, view);
    gl.uniformMatrix4fv(this.uModel, false, mat4HudBillboard(headPos, yawRad));
    gl.uniform1f(this.uOpacity, opacity);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.uniform1i(this.uHudTex, 0);

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
    gl.enable(gl.DEPTH_TEST);
  }
}

class SixDoFApp {
  constructor() {
    this.canvas = document.getElementById("gl-canvas");
    this.titleEl = document.getElementById("scene-title");
    this.metaEl = document.getElementById("scene-meta");
    this.toastEl = document.getElementById("status-toast");
    this.thumbStrip = document.getElementById("thumb-strip");
    this.btnPrev = document.getElementById("btn-prev");
    this.btnNext = document.getElementById("btn-next");
    this.btnSway = document.getElementById("btn-sway");
    this.btnRecenter = document.getElementById("btn-recenter");
    this.btnVr = document.getElementById("btn-vr");

    this.gl = this.canvas.getContext("webgl2", {
      antialias: true,
      alpha: false,
      depth: true,
      xrCompatible: true,
    });
    if (!this.gl) {
      this.showToast("WebGL2 is required to view 6DoF scenes.", 10000);
      throw new Error("WebGL2 unavailable");
    }

    const gl = this.gl;
    this.maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.prog = linkProgram(gl, VS_SCENE, FS_SCENE);
    this.uProj = gl.getUniformLocation(this.prog, "uProj");
    this.uView = gl.getUniformLocation(this.prog, "uView");
    this.uSceneOffset = gl.getUniformLocation(this.prog, "uSceneOffset");
    this.uColorTex = gl.getUniformLocation(this.prog, "uColorTex");
    this.uAlphaTex = gl.getUniformLocation(this.prog, "uAlphaTex");
    this.uPassMode = gl.getUniformLocation(this.prog, "uPassMode");
    this.uVignette = gl.getUniformLocation(this.prog, "uVignette");
    this.hud = new VrHudOverlay(gl);

    this.scenes = [];
    this.currentIndex = 0;
    this.activeScene = null;
    this.loadToken = 0;

    // 0 = Combined 6DoF, 1 = FG only, 2 = BG only, 3 = Depth heatmap
    this.viewMode = 0;

    // Desktop camera state
    this.camYaw = 0;
    this.camPitch = 0;
    this.camFovDeg = 76;
    this.camPos = [0, 0, 0];
    this.autoSway = false;
    this.keys = new Set();
    this.dragging = false;
    this.lastPtr = [0, 0];
    this.lastTimeMs = performance.now();

    // WebXR state
    this.xrSession = null;
    this.xrRefSpace = null;
    this.xrSceneOffset = [0, 0, 0];
    this.lastXrHeadPos = [0, 0, 0];
    this.xrStickLatched = false;
    this.xrPrevButtons = new Map();

    this.bindUI();
    this.resizeCanvas();
    window.addEventListener("resize", () => this.resizeCanvas());
    this.checkXrSupport();
    this.initGallery();
  }

  showToast(msg, durationMs = 2600) {
    this.toastEl.textContent = msg;
    this.toastEl.classList.add("is-visible");
    clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => this.toastEl.classList.remove("is-visible"), durationMs);
  }

  resizeCanvas() {
    if (this.xrSession) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  bindUI() {
    this.btnPrev.addEventListener("click", () => this.stepScene(-1));
    this.btnNext.addEventListener("click", () => this.stepScene(1));
    this.btnRecenter.addEventListener("click", () => this.recenterDesktop());
    this.btnSway.addEventListener("click", () => {
      this.autoSway = !this.autoSway;
      this.btnSway.setAttribute("aria-pressed", String(this.autoSway));
      if (!this.autoSway) this.camPos = [0, 0, 0];
    });
    this.btnVr.addEventListener("click", () => this.toggleXR());

    for (const chip of document.querySelectorAll(".chip[data-mode]")) {
      chip.addEventListener("click", () => {
        this.viewMode = Number(chip.dataset.mode);
        for (const c of document.querySelectorAll(".chip[data-mode]")) {
          c.classList.toggle("is-active", c === chip);
        }
      });
    }

    this.canvas.addEventListener("pointerdown", (e) => {
      this.dragging = true;
      this.lastPtr = [e.clientX, e.clientY];
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastPtr[0];
      const dy = e.clientY - this.lastPtr[1];
      this.lastPtr = [e.clientX, e.clientY];
      this.camYaw += dx * 0.0035;
      this.camPitch = clamp(this.camPitch + dy * 0.0035, -1.48, 1.48);
    });
    this.canvas.addEventListener("pointerup", () => {
      this.dragging = false;
    });
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.camFovDeg = clamp(this.camFovDeg + e.deltaY * 0.04, 42, 105);
      },
      { passive: false }
    );

    window.addEventListener("keydown", (e) => {
      const k = e.key.toLowerCase();
      if (k === "[") {
        this.stepScene(-1);
        return;
      }
      if (k === "]") {
        this.stepScene(1);
        return;
      }
      if (k === "r") {
        this.recenterDesktop();
        return;
      }
      this.keys.add(k);
    });
    window.addEventListener("keyup", (e) => this.keys.delete(e.key.toLowerCase()));
  }

  recenterDesktop() {
    this.camPos = [0, 0, 0];
    this.camYaw = 0;
    this.camPitch = 0;
    this.autoSway = false;
    this.btnSway.setAttribute("aria-pressed", "false");
  }

  async checkXrSupport() {
    if (!navigator.xr) {
      this.btnVr.textContent = "VR needs Quest HTTPS";
      this.btnVr.disabled = true;
      return;
    }
    try {
      const supported = await navigator.xr.isSessionSupported("immersive-vr");
      if (supported) {
        this.btnVr.textContent = "Enter VR";
        this.btnVr.disabled = false;
      } else {
        this.btnVr.textContent = "No VR Headset";
        this.btnVr.disabled = true;
      }
    } catch {
      this.btnVr.textContent = "VR Unavailable";
      this.btnVr.disabled = true;
    }
  }

  async initGallery() {
    try {
      const resp = await fetch("/scenes/gallery.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const manifest = await resp.json();
      this.scenes = manifest.scenes || [];
      if (this.scenes.length === 0) {
        this.titleEl.textContent = "No 6DoF scenes exported yet";
        this.metaEl.textContent = "Run `vr360 export-6dof` first.";
        return;
      }
      this.renderThumbnails();
      await this.loadScene(0);
    } catch (err) {
      this.titleEl.textContent = "Failed to load gallery";
      this.metaEl.textContent = String(err);
    }
    requestAnimationFrame((t) => this.desktopLoop(t));
  }

  renderThumbnails() {
    this.thumbStrip.innerHTML = "";
    this.scenes.forEach((sc, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "thumb-btn";
      btn.dataset.index = String(idx);

      const img = document.createElement("img");
      img.src = `/scenes/${sc.thumb}`;
      img.alt = sc.title;
      img.loading = "lazy";

      const lbl = document.createElement("span");
      lbl.className = "thumb-label";
      lbl.textContent = sc.title;

      btn.append(img, lbl);
      btn.addEventListener("click", () => this.loadScene(idx));
      this.thumbStrip.append(btn);
    });
  }

  stepScene(delta) {
    if (this.scenes.length <= 1) return;
    const next = (this.currentIndex + delta + this.scenes.length) % this.scenes.length;
    this.loadScene(next);
  }

  async loadScene(index) {
    if (!this.scenes[index]) return;
    this.currentIndex = index;
    const entry = this.scenes[index];
    const token = ++this.loadToken;

    for (const btn of this.thumbStrip.querySelectorAll(".thumb-btn")) {
      btn.classList.toggle("is-active", Number(btn.dataset.index) === index);
    }

    const counter = `${index + 1} / ${this.scenes.length}`;
    this.titleEl.textContent = entry.title;
    this.metaEl.textContent = `${counter} · Loading…`;
    this.showToast(`Loading ${entry.title}…`, 4000);
    this.hud.showMessage(`${counter}  ·  ${entry.title}`, "Loading 6DoF scene…", 4000);

    try {
      const base = `/scenes/${entry.path}`;
      const meta = await (await fetch(`${base}/scene.json`)).json();
      const files = meta.files;

      const [fgDepthBuf, bgDepthBuf, fgMaskBuf, fgColorTex, bgColorTex, fgAlphaTex] = await Promise.all([
        fetch(`${base}/${files.fg_depth}`).then((r) => r.arrayBuffer()),
        fetch(`${base}/${files.bg_depth}`).then((r) => r.arrayBuffer()),
        fetch(`${base}/${files.fg_mask}`).then((r) => r.arrayBuffer()),
        loadTexture(this.gl, `${base}/${files.fg_color}`, { maxTexSize: this.maxTexSize }),
        loadTexture(this.gl, `${base}/${files.bg_color}`, { maxTexSize: this.maxTexSize }),
        loadTexture(this.gl, `${base}/${files.fg_alpha}`, { maxTexSize: this.maxTexSize, isAlpha: true }),
      ]);

      if (token !== this.loadToken) {
        this.gl.deleteTexture(fgColorTex);
        this.gl.deleteTexture(bgColorTex);
        this.gl.deleteTexture(fgAlphaTex);
        return;
      }

      const bgMesh = buildSphericalMesh(
        this.gl,
        new Uint16Array(bgDepthBuf),
        meta.bg_mesh_width,
        meta.bg_mesh_height,
        meta.log_min,
        meta.log_max,
        null,
        0
      );
      const fgMesh = buildSphericalMesh(
        this.gl,
        new Uint16Array(fgDepthBuf),
        meta.fg_mesh_width,
        meta.fg_mesh_height,
        meta.log_min,
        meta.log_max,
        new Uint8Array(fgMaskBuf),
        meta.cliff_log_thresh || 0.16
      );

      this.disposeActiveScene();
      this.activeScene = { meta, bgMesh, fgMesh, fgColorTex, bgColorTex, fgAlphaTex };

      const modeTag = meta.inpaint_mode === "fast" ? "CPU Preview" : "Full Quality";
      const camModel = meta.camera?.model ? ` · ${meta.camera.model}` : "";
      this.metaEl.textContent = `${counter} · ${meta.tex_width}×${meta.tex_height} · ${modeTag} (${meta.bundle_mb} MB)${camModel}`;
      this.showToast(`${entry.title} ready`, 1400);
      this.hud.showMessage(
        `${counter}  ·  ${entry.title}`,
        "Right Trigger / Pinch: Next   ·   Left: Prev   ·   Grip: Recenter",
        3500
      );
    } catch (err) {
      this.metaEl.textContent = `Error: ${err}`;
      this.showToast(`Failed to load ${entry.title}`, 4000);
    }
  }

  disposeActiveScene() {
    if (!this.activeScene) return;
    const gl = this.gl;
    disposeMesh(gl, this.activeScene.bgMesh);
    disposeMesh(gl, this.activeScene.fgMesh);
    gl.deleteTexture(this.activeScene.fgColorTex);
    gl.deleteTexture(this.activeScene.bgColorTex);
    gl.deleteTexture(this.activeScene.fgAlphaTex);
    this.activeScene = null;
  }

  drawSceneForEye(projMat, viewMat, headPos, sceneOffset, nowMs, showVrHud = false, hudYaw = 0) {
    const gl = this.gl;
    if (!this.activeScene) return;
    const { meta, bgMesh, fgMesh, fgColorTex, bgColorTex, fgAlphaTex } = this.activeScene;

    const dx = headPos[0] - sceneOffset[0];
    const dy = headPos[1] - sceneOffset[1];
    const dz = headPos[2] - sceneOffset[2];
    const dist = Math.hypot(dx, dy, dz);
    const vig = smoothstep(meta.vignette_start_m ?? 0.35, meta.vignette_end_m ?? 0.55, dist);

    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(this.uProj, false, projMat);
    gl.uniformMatrix4fv(this.uView, false, viewMat);
    gl.uniform3fv(this.uSceneOffset, sceneOffset);
    gl.uniform1f(this.uVignette, vig);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE);

    // Depth heatmap mode
    if (this.viewMode === 3) {
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.uniform1i(this.uPassMode, 3);
      gl.bindVertexArray(bgMesh.vao);
      gl.drawElements(gl.TRIANGLES, bgMesh.indexCount, gl.UNSIGNED_INT, 0);
      if (fgMesh.indexCount > 0) {
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(-1.0, -1.0);
        gl.bindVertexArray(fgMesh.vao);
        gl.drawElements(gl.TRIANGLES, fgMesh.indexCount, gl.UNSIGNED_INT, 0);
      }
      gl.bindVertexArray(null);
      if (showVrHud) this.hud.draw(projMat, viewMat, headPos, hudYaw, nowMs);
      return;
    }

    // Pass 1: Layer 1 (Opaque 360° Background Shell)
    if (this.viewMode === 0 || this.viewMode === 2) {
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, bgColorTex);
      gl.uniform1i(this.uColorTex, 0);
      gl.uniform1i(this.uPassMode, 0);
      gl.bindVertexArray(bgMesh.vao);
      gl.drawElements(gl.TRIANGLES, bgMesh.indexCount, gl.UNSIGNED_INT, 0);
    }

    // Pass 2A + 2B: Layer 0 (Foreground Shell with cliff-dropped mesh + crisp 8K alpha)
    if ((this.viewMode === 0 || this.viewMode === 1) && fgMesh.indexCount > 0) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, fgColorTex);
      gl.uniform1i(this.uColorTex, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, fgAlphaTex);
      gl.uniform1i(this.uAlphaTex, 1);

      gl.bindVertexArray(fgMesh.vao);
      gl.enable(gl.POLYGON_OFFSET_FILL);

      // 2A: Opaque core writes hardware depth for multi-person Z-occlusion
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.polygonOffset(-1.0, -1.0);
      gl.uniform1i(this.uPassMode, 1);
      gl.drawElements(gl.TRIANGLES, fgMesh.indexCount, gl.UNSIGNED_INT, 0);

      // 2B: Soft ViTMatte hair fringe blends cleanly over both BG and opaque FG
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.polygonOffset(-2.0, -2.0);
      gl.uniform1i(this.uPassMode, 2);
      gl.drawElements(gl.TRIANGLES, fgMesh.indexCount, gl.UNSIGNED_INT, 0);

      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.disable(gl.POLYGON_OFFSET_FILL);
    }

    gl.bindVertexArray(null);
    if (showVrHud) {
      this.hud.draw(projMat, viewMat, headPos, hudYaw, nowMs);
    }
  }

  desktopLoop(nowMs) {
    if (this.xrSession) return;
    const dt = Math.min(0.05, (nowMs - this.lastTimeMs) / 1000);
    this.lastTimeMs = nowMs;

    if (this.autoSway) {
      const t = nowMs * 0.0012;
      this.camPos[0] = 0.14 * Math.sin(t);
      this.camPos[1] = 0.045 * Math.sin(2 * t);
      this.camPos[2] = 0.08 * Math.cos(t);
    } else {
      const speed = 0.45 * dt;
      const fwdX = -Math.sin(this.camYaw);
      const fwdZ = -Math.cos(this.camYaw);
      const rgtX = Math.cos(this.camYaw);
      const rgtZ = -Math.sin(this.camYaw);

      if (this.keys.has("w") || this.keys.has("arrowup")) {
        this.camPos[0] += fwdX * speed;
        this.camPos[2] += fwdZ * speed;
      }
      if (this.keys.has("s") || this.keys.has("arrowdown")) {
        this.camPos[0] -= fwdX * speed;
        this.camPos[2] -= fwdZ * speed;
      }
      if (this.keys.has("d") || this.keys.has("arrowright")) {
        this.camPos[0] += rgtX * speed;
        this.camPos[2] += rgtZ * speed;
      }
      if (this.keys.has("a") || this.keys.has("arrowleft")) {
        this.camPos[0] -= rgtX * speed;
        this.camPos[2] -= rgtZ * speed;
      }
      if (this.keys.has("e")) this.camPos[1] += speed;
      if (this.keys.has("q")) this.camPos[1] -= speed;

      // Clamp desktop lean within generous 0.42 m sphere
      const mag = Math.hypot(this.camPos[0], this.camPos[1], this.camPos[2]);
      if (mag > 0.42) {
        const s = 0.42 / mag;
        this.camPos[0] *= s;
        this.camPos[1] *= s;
        this.camPos[2] *= s;
      }
    }

    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.04, 0.05, 0.07, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const proj = mat4Perspective((this.camFovDeg * Math.PI) / 180, aspect, 0.08, 150.0);
    const view = mat4ViewFromCamera(this.camPos, this.camYaw, this.camPitch);
    this.drawSceneForEye(proj, view, this.camPos, [0, 0, 0], nowMs, false);

    requestAnimationFrame((t) => this.desktopLoop(t));
  }

  async toggleXR() {
    if (this.xrSession) {
      await this.xrSession.end();
      return;
    }
    try {
      await this.gl.makeXRCompatible();
      const session = await navigator.xr.requestSession("immersive-vr", {
        optionalFeatures: ["local", "hand-tracking"],
      });
      this.xrSession = session;
      this.btnVr.textContent = "Exit VR";
      this.xrSceneOffset = [0, 0, 0];

      session.addEventListener("end", () => {
        this.xrSession = null;
        this.xrRefSpace = null;
        this.btnVr.textContent = "Enter VR";
        this.resizeCanvas();
        requestAnimationFrame((t) => this.desktopLoop(t));
      });

      // Works with BOTH Quest Touch Plus triggers AND bare-hand pinch gestures!
      session.addEventListener("select", (ev) => {
        if (ev.inputSource?.handedness === "left") {
          this.stepScene(-1);
        } else {
          this.stepScene(1);
        }
      });

      session.addEventListener("squeeze", () => this.recenterXR());

      const nativeScale =
        typeof XRWebGLLayer.getNativeFramebufferScaleFactor === "function"
          ? clamp(XRWebGLLayer.getNativeFramebufferScaleFactor(session), 1.0, 1.5)
          : 1.0;
      const glLayer = new XRWebGLLayer(session, this.gl, { framebufferScaleFactor: nativeScale });
      session.updateRenderState({ baseLayer: glLayer, depthNear: 0.08, depthFar: 150.0 });
      this.xrRefSpace = await session.requestReferenceSpace("local");

      const entry = this.scenes[this.currentIndex];
      if (entry) {
        this.hud.showMessage(
          `${this.currentIndex + 1} / ${this.scenes.length}  ·  ${entry.title}`,
          "Right Trigger / Pinch: Next   ·   Left: Prev   ·   Grip: Recenter",
          4500
        );
      }

      session.requestAnimationFrame((t, frame) => this.xrLoop(t, frame));
    } catch (err) {
      this.showToast(`Could not start VR: ${err}`, 4000);
    }
  }

  recenterXR() {
    this.xrSceneOffset = [...this.lastXrHeadPos];
    this.hud.showMessage("Recentered 6DoF origin", "Lean and tilt freely around your new seat position", 2200);
  }

  pollXrControllers(session) {
    let stickActive = false;
    for (const src of session.inputSources) {
      const gp = src.gamepad;
      if (!gp) continue;

      // Thumbstick flick Left/Right -> Prev/Next photo
      const ax = gp.axes.length >= 3 ? gp.axes[2] : gp.axes[0] || 0;
      if (Math.abs(ax) > 0.65) {
        stickActive = true;
        if (!this.xrStickLatched) {
          this.xrStickLatched = true;
          this.stepScene(ax > 0 ? 1 : -1);
        }
      }

      // Face buttons: A (right[4]) Next, X (left[4]) Prev, B/Y ([5]) Recenter
      const key = src.handedness || "none";
      const prev = this.xrPrevButtons.get(key) || [];
      const cur = gp.buttons.map((b) => Boolean(b.pressed));
      if (cur[4] && !prev[4]) {
        this.stepScene(src.handedness === "left" ? -1 : 1);
      }
      if (cur[5] && !prev[5]) {
        this.recenterXR();
      }
      this.xrPrevButtons.set(key, cur);
    }
    if (!stickActive) this.xrStickLatched = false;
  }

  xrLoop(nowMs, frame) {
    const session = frame.session;
    session.requestAnimationFrame((t, f) => this.xrLoop(t, f));
    this.pollXrControllers(session);

    const pose = frame.getViewerPose(this.xrRefSpace);
    if (!pose) return;

    const p = pose.transform.position;
    this.lastXrHeadPos = [p.x, p.y, p.z];

    // Extract viewer yaw for subtle floating HUD
    const q = pose.transform.orientation;
    const siny = 2 * (q.w * q.y + q.z * q.x);
    const cosy = 1 - 2 * (q.y * q.y + q.x * q.x);
    const viewerYaw = Math.atan2(siny, cosy);

    const gl = this.gl;
    const glLayer = session.renderState.baseLayer;
    gl.bindFramebuffer(gl.FRAMEBUFFER, glLayer.framebuffer);
    gl.clearColor(0.03, 0.04, 0.06, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    for (const view of pose.views) {
      const vp = glLayer.getViewport(view);
      gl.viewport(vp.x, vp.y, vp.width, vp.height);
      const vpPos = view.transform.position;
      this.drawSceneForEye(
        view.projectionMatrix,
        view.transform.inverse.matrix,
        [vpPos.x, vpPos.y, vpPos.z],
        this.xrSceneOffset,
        nowMs,
        true,
        viewerYaw
      );
    }
  }
}

window.addEventListener("DOMContentLoaded", () => {
  new SixDoFApp();
});
