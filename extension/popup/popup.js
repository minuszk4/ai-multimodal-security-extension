/**
 * AI Web — popup.js
 * Controller chính của Extension Popup
 * 
 * Kiến trúc:
 *  - ApiService     : Giao tiếp với Backend FastAPI
 *  - StateManager   : Quản lý state toàn cục
 *  - UIController   : Cập nhật DOM
 *  - DeepfakeModule : Logic hiển thị Deepfake results
 *  - PhishingModule : Logic hiển thị Phishing results
 *  - XAIModule      : Hiển thị giải thích AI
 */

// ============================================================
// CONFIG — Thay đổi API_BASE_URL khi deploy backend
// ============================================================
const CONFIG = {
  API_BASE_URL: 'http://localhost:8000',
  ENDPOINTS: {
    health: '/health',
    deepfake: '/api/v1/deepfake/analyze',
    videoDeepfake: '/api/v1/deepfake/video/analyze',
    phishing: '/api/v1/phishing/analyze',
    fusion: '/api/v1/fusion/analyze',
  },
  RISK_THRESHOLD: 70,
};

// ============================================================
// STATE
// ============================================================
const State = {
  currentUrl: '',
  currentTitle: '',
  scanMode: 'full',
  isScanning: false,
  mediaItems: [],
  currentTabId: null,
  mediaMode: 'image',
  mediaFilter: '',
  selectedImages: new Set(),
  selectedVideo: null,
  mediaResults: new Map(),
  mediaAbortController: null,
  mediaSessionId: null,
  mediaActiveId: null,
  mediaProgress: '',
  mediaNotice: '',
  mediaStageDetail: '',
  mediaQueueIds: [],
  mediaStatuses: new Map(),
  mediaStartedAt: 0,
  mediaSegment: null,
  deepfakeDetailTab: 'scanner',
  scannerTabMode: false,
  scannerTabId: null,
  mediaTimer: null,
  results: null,
  settings: {
    apiEndpoint: CONFIG.API_BASE_URL,
    enableDeepfake: true,
    enablePhishing: true,
    autoScan: false,
    showXai: true,
    riskThreshold: CONFIG.RISK_THRESHOLD,
    deepfakeDetector: 'dinov2_frequency',
  },
};

if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
  chrome.runtime.onMessage.addListener((message, sender) => {
    if (message?.action !== 'mediaItemsChanged' || sender.tab?.id !== State.currentTabId || !Array.isArray(message.media)) return;
    State.mediaItems = message.media;
    const liveIds = new Set(message.media.map(item => item.id));
    State.selectedImages = new Set([...State.selectedImages].filter(id => liveIds.has(id)));
    if (State.selectedVideo && !liveIds.has(State.selectedVideo)) State.selectedVideo = null;
    const scanner = document.getElementById('deepfakeDetailContent');
    if (scanner?.querySelector('.scanner-panel')) renderMediaScanner();
  });
}

const YuNetClientFilter = {
  sessionPromise: null,
  initializationMs: null,
  threshold: 0.60,
  async session() {
    if (!globalThis.ort) throw new Error('ONNX Runtime Web chưa được tải.');
    if (!this.sessionPromise) {
      ort.env.wasm.wasmPaths = chrome.runtime.getURL('vendor/ort/');
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      const started = performance.now();
      this.sessionPromise = ort.InferenceSession.create(
        chrome.runtime.getURL('vendor/face_detection_yunet_2026may.onnx'),
        { executionProviders: ['wasm'], graphOptimizationLevel: 'all' },
      ).then(session => {
        this.initializationMs = performance.now() - started;
        return session;
      }).catch(error => {
        this.sessionPromise = null;
        throw error;
      });
    }
    return this.sessionPromise;
  },
  async hasFace(imageData) {
    const session = await this.session();
    const started = performance.now();
    const srcWidth = imageData.width, srcHeight = imageData.height;
    const scale = Math.min(1, 320 / Math.max(srcWidth, srcHeight));
    const width = Math.max(32, Math.ceil(srcWidth * scale / 32) * 32);
    const height = Math.max(32, Math.ceil(srcHeight * scale / 32) * 32);
    const input = new Float32Array(3 * width * height);
    const rgba = imageData.data;
    for (let y = 0; y < height; y++) {
      const sourceY = Math.min(srcHeight - 1, Math.floor(y / scale));
      for (let x = 0; x < width; x++) {
        const sourceX = Math.min(srcWidth - 1, Math.floor(x / scale));
        const pixel = (sourceY * srcWidth + sourceX) * 4;
        const offset = y * width + x;
        input[offset] = rgba[pixel + 2];
        input[width * height + offset] = rgba[pixel + 1];
        input[2 * width * height + offset] = rgba[pixel];
      }
    }
    const outputs = await session.run({ input: new ort.Tensor('float32', input, [1, 3, height, width]) });
    const proposals = [];
    for (const stride of [8, 16, 32]) {
      const featureWidth = width / stride;
      const cls = outputs[`cls_${stride}`].data;
      const obj = outputs[`obj_${stride}`].data;
      const boxes = outputs[`bbox_${stride}`].data;
      for (let index = 0; index < cls.length; index++) {
        const score = Math.sqrt(Math.max(0, Math.min(1, cls[index])) * Math.max(0, Math.min(1, obj[index])));
        if (score < this.threshold) continue;
        const row = Math.floor(index / featureWidth), col = index % featureWidth;
        const centerX = (col + boxes[index * 4]) * stride;
        const centerY = (row + boxes[index * 4 + 1]) * stride;
        const boxWidth = Math.exp(Math.max(-10, Math.min(10, boxes[index * 4 + 2]))) * stride;
        const boxHeight = Math.exp(Math.max(-10, Math.min(10, boxes[index * 4 + 3]))) * stride;
        proposals.push({
          x: (centerX - boxWidth / 2) / scale,
          y: (centerY - boxHeight / 2) / scale,
          w: boxWidth / scale,
          h: boxHeight / scale,
          score,
        });
      }
    }
    proposals.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const candidate of proposals.slice(0, 5000)) {
      const overlaps = kept.some(other => {
        const left = Math.max(candidate.x, other.x), top = Math.max(candidate.y, other.y);
        const right = Math.min(candidate.x + candidate.w, other.x + other.w);
        const bottom = Math.min(candidate.y + candidate.h, other.y + other.h);
        const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
        const union = candidate.w * candidate.h + other.w * other.h - intersection;
        return union > 0 && intersection / union > 0.30;
      });
      if (!overlaps) kept.push(candidate);
      if (kept.length >= 50) break;
    }
    return { found: kept.length > 0, elapsedMs: performance.now() - started, faceCount: kept.length };
  },
};

function buildSafePagePayload(pageUrl, domFeatures = {}, htmlSnapshot = '') {
  const parsed = new URL(pageUrl);
  if (!['http:', 'https:'].includes(parsed.protocol) || !parsed.hostname) {
    throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
  }
  const original = String(pageUrl || '');
  const path = parsed.pathname || '/';
  const queryParameterCount = parsed.search ? parsed.search.slice(1).split('&').filter(Boolean).length : 0;
  const metrics = {
    url_length: Math.min(4096, original.length),
    path_length: Math.min(4096, path.length),
    path_depth: Math.min(128, path.split('/').filter(Boolean).length),
    query_parameter_count: Math.min(256, queryParameterCount),
    special_character_count: Math.min(4096, [...original].filter(ch => !/[\p{L}\p{N}./:?&=#%-]/u.test(ch)).length),
  };
  const modelUrl = new URL(parsed.href);
  modelUrl.username = '';
  modelUrl.password = '';
  modelUrl.hash = '';
  for (const key of [...modelUrl.searchParams.keys()]) {
    if (/(token|session|auth|pass|email|phone|otp|secret|api.?key|access.?key|user.?id|verification|code)/i.test(key)) {
      modelUrl.searchParams.set(key, '[redacted]');
    }
  }
  parsed.username = '';
  parsed.password = '';
  parsed.pathname = '/';
  parsed.search = '';
  parsed.hash = '';
  const safeDom = { ...(domFeatures || {}), page_url_metrics: metrics };
  delete safeDom.page_text;
  return {
    url: parsed.origin + '/', model_url: modelUrl.href, dom: safeDom,
    html_snapshot: String(htmlSnapshot || '').slice(0, 1_000_000)
  };
}

function confirmRemotePageSubmission(includeMedia = false) {
  let endpoint;
  try { endpoint = new URL(State.settings.apiEndpoint); }
  catch { throw new Error('API Endpoint không hợp lệ.'); }
  const localHosts = new Set(['localhost', '127.0.0.1', '[::1]']);
  if (localHosts.has(endpoint.hostname)) return true;
  const mediaNotice = includeMedia ? ' và media bạn đã chọn' : '';
  return window.confirm(`Tiện ích sẽ gửi URL đã khử thông tin nhạy cảm, HTML/DOM đã lọc, văn bản trang${mediaNotice} tới API từ xa. Không gửi giá trị trường nhập hoặc cookie. Bạn có đồng ý tiếp tục?`);
}

function confirmRemoteMediaSubmission(mediaType) {
  let endpoint;
  try { endpoint = new URL(State.settings.apiEndpoint); }
  catch { throw new Error('API Endpoint không hợp lệ.'); }
  if (['localhost', '127.0.0.1', '[::1]'].includes(endpoint.hostname)) return true;
  return window.confirm(`Tiện ích sẽ gửi ${mediaType} bạn đã chọn cùng địa chỉ trang đã rút gọn (chỉ tên miền) tới API từ xa để phân tích. Không gửi cookie hoặc giá trị trường nhập. Bạn có đồng ý tiếp tục?`);
}

function redactPhishingResultForStorage(result) {
  if (!result || typeof result !== 'object') return result;
  const copy = JSON.parse(JSON.stringify(result));
  if (copy.content_analysis) delete copy.content_analysis.title;
  return copy;
}

// ============================================================
// API SERVICE — Swap ra model thật ở đây
// ============================================================
const ApiService = {
  async checkHealth(baseUrl) {
    const res = await fetch(`${baseUrl}${CONFIG.ENDPOINTS.health}`, {
      signal: AbortSignal.timeout(3000),
    });
    return res.json();
  },

  /**
   * Phân tích Deepfake
   * @param {string} pageUrl - URL của trang
   * @param {Array}  mediaItems - [{src, type}] danh sách hình ảnh/video
   * @returns {DeepfakeResult}
   */
  async startMediaSession(mode, signal) {
    const res = await fetch(`${State.settings.apiEndpoint}/api/v1/deepfake/session`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
      signal: combineRequestTimeout(signal),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body.session_id;
  },

  async finishMediaSession(sessionId) {
    if (!sessionId) return;
    try {
      await fetch(`${State.settings.apiEndpoint}/api/v1/deepfake/session/${encodeURIComponent(sessionId)}`, {
        method: 'DELETE',
        signal: AbortSignal.timeout(3000),
      });
    } catch { /* Session expires server-side if the connection was lost. */ }
  },

  async analyzeDeepfake(pageUrl, mediaItems, signal, sessionId) {
    const safePage = buildSafePagePayload(pageUrl);
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.deepfake}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Scan-Session-ID': sessionId },
      body: JSON.stringify({
        url: safePage.url, media: mediaItems,
        detector_model: State.settings.deepfakeDetector || undefined,
      }),
      signal: combineRequestTimeout(signal),
    });
    const payload = await res.json();
    if (!res.ok) {
      const error = new Error(payload.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return payload;
  },

  async analyzeVideo(pageUrl, payload, signal) {
    const safePage = buildSafePagePayload(pageUrl);
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.videoDeepfake}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        url: safePage.url, detector_model: State.settings.deepfakeDetector || undefined, ...payload,
      }),
      signal: combineRequestTimeout(signal),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },

  /**
   * Phân tích Phishing/Scam
   * @param {string} pageUrl - URL đầy đủ
   * @param {string} pageContent - Nội dung text của trang (từ content script)
   * @param {object} domFeatures - Đặc trưng DOM (forms, links, etc.)
   * @returns {PhishingResult}
   */
  async analyzePhishing(pageUrl, pageContent, domFeatures, htmlSnapshot = '') {
    const safePage = buildSafePagePayload(pageUrl, domFeatures, htmlSnapshot);
    if (!confirmRemotePageSubmission()) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');

    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.phishing}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        url: safePage.url, model_url: safePage.model_url,
        content: pageContent, html_snapshot: safePage.html_snapshot, dom: safePage.dom
      }),
      signal: AbortSignal.timeout(65000),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },

  async analyzeFusion(pageUrl, mediaItems, pageData) {
    const safePage = buildSafePagePayload(pageUrl, pageData.dom || {}, pageData.html_snapshot || '');
    if (!confirmRemotePageSubmission(true)) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.fusion}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        url: safePage.url, model_url: safePage.model_url, media: mediaItems,
        detector_model: State.settings.deepfakeDetector || undefined,
        content: pageData.content || '', html_snapshot: safePage.html_snapshot, dom: safePage.dom
      }),
      signal: AbortSignal.timeout(65000),
    });
    const body = await res.json();
    if (!res.ok) {
      const error = new Error(body.detail || `Backend error ${res.status}`);
      error.status = res.status;
      throw error;
    }
    return body;
  },
};

function combineRequestTimeout(signal) {
  const timeout = AbortSignal.timeout(65000);
  return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

function isRetryableScanError(error) {
  if (!error || error.name === 'AbortError') return false;
  return error.name === 'TimeoutError' || error instanceof TypeError ||
    error.status === 408 || error.status === 429 || (error.status >= 500 && error.status <= 599);
}

// ============================================================
// RISK HELPERS
// ============================================================
function getRiskThresholds() {
  const raw = Number(State.settings.riskThreshold);
  const danger = Number.isFinite(raw) ? Math.min(90, Math.max(50, raw)) : CONFIG.RISK_THRESHOLD;
  const warning = Math.min(40, Math.max(20, danger - 20));
  return { danger, warning };
}

function isCalibratedScoreType(scoreType) {
  return ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(scoreType);
}

function getScanButtonLabel(mode) {
  return ({
    full: 'Kiểm tra tất cả',
    phishing: 'Kiểm tra trang web',
    deepfake: 'Chọn ảnh/video',
  })[mode] || 'Kiểm tra tất cả';
}

function getRiskLevel(score) {
  const { danger, warning } = getRiskThresholds();
  if (score >= danger) return 'danger';
  if (score >= warning) return 'warning';
  return 'safe';
}

function getPipelineStatusLabel(status) {
  return ({
    COMPLETED: 'Đã hoàn tất', PARTIAL: 'Kết quả chưa đầy đủ', NO_DATA: 'Chưa đủ dữ liệu', MODEL_NOT_CONFIGURED: 'Bộ phân tích chưa sẵn sàng',
    MODEL_ERROR: 'Đã xảy ra lỗi khi phân tích', PROCESSING: 'Đang kiểm tra', MOCK: 'Kết quả thử nghiệm', CANCELLED: 'Đã dừng', API_UNAVAILABLE: 'Không kết nối được dịch vụ',
    UNAVAILABLE: 'Hiện chưa khả dụng', UNVALIDATED: 'Kết quả chưa được kiểm chứng', VALIDATED: 'Đã được kiểm chứng', NOT_AVAILABLE: 'Chưa có dữ liệu', UNKNOWN: 'Chưa xác định',
    COMPLETED_WITH_WARNINGS: 'Hoàn tất nhưng còn lưu ý'
  })[status] || String(status || 'Chưa rõ trạng thái');
}

function isVerificationInterstitial(title) {
  return /just a moment|attention required|checking your browser|verify you are human|security check/i.test(String(title || ''));
}

function getRiskLabel(score) {
  const { danger, warning } = getRiskThresholds();
  if (score >= danger) return 'Rủi ro cao';
  if (score >= warning) return 'Cần chú ý';
  return 'Rủi ro thấp';
}

function getScoreColor(score) {
  const { danger, warning } = getRiskThresholds();
  if (score >= danger) return 'score-danger';
  if (score >= warning) return 'score-warning';
  return 'score-safe';
}

function getBarClass(score) {
  const { danger, warning } = getRiskThresholds();
  if (score >= danger) return 'bar-danger';
  if (score >= warning) return 'bar-warning';
  return 'bar-safe';
}

function getXaiColor(weight, direction) {
  if (direction === 'negative') return `rgba(16,185,129,${0.3 + weight * 0.7})`;
  if (weight > 0.3) return `rgba(244,63,94,${0.3 + weight * 0.7})`;
  return `rgba(245,158,11,${0.3 + weight * 0.7})`;
}

const RELATION_GRAPH_DECISION_POLICY = {
  STRUCTURAL_CONVERGENCE: {
    level: 'warning',
    badge: 'Hội tụ cấu trúc',
    gaugeText: '?',
    gaugeMax: 'đồ thị DOM',
    ringPercent: 75,
    summary: 'Đồ thị ghi nhận đường cấu trúc mạnh giữa ảnh bị nhánh Deepfake đánh dấu và CTA nhạy cảm trên trang bị nhánh Phishing đánh dấu.',
    bannerLevel: 'warning',
    shouldWarnPage: true,
  },
  REVIEW_RELATIONAL_SUPPORT: {
    level: 'warning',
    badge: 'Cần xem xét liên kết',
    gaugeText: '?',
    gaugeMax: 'bằng chứng DOM',
    ringPercent: 55,
    summary: 'Hai nhánh cùng có tín hiệu và CTA nhạy cảm xuất hiện gần ảnh, nhưng đường liên kết DOM chưa đủ mạnh để kết luận hội tụ.',
    bannerLevel: null,
    shouldWarnPage: false,
  },
  BRANCH_CONVERGENCE: {
    level: 'warning',
    badge: 'Hai nhánh cảnh báo',
    gaugeText: '?',
    gaugeMax: 'đồ thị DOM',
    ringPercent: 60,
    summary: 'Hai nhánh Phishing và Deepfake cùng phát tín hiệu; chưa thấy đường DOM nối ảnh với CTA nhạy cảm.',
    bannerLevel: null,
    shouldWarnPage: false,
  },
  BRANCH_CONVERGENCE_NO_LINKED_ACTION: {
    level: 'warning',
    badge: 'Hai nhánh cảnh báo',
    gaugeText: '?',
    gaugeMax: 'đồ thị DOM',
    ringPercent: 60,
    summary: 'Hai nhánh Phishing và Deepfake cùng phát tín hiệu; chưa thấy đường DOM nối ảnh với CTA nhạy cảm.',
    bannerLevel: null,
    shouldWarnPage: false,
  },
  SINGLE_MODALITY_SIGNAL: {
    level: 'warning',
    badge: 'Cảnh báo một nhánh',
    gaugeText: '?',
    gaugeMax: 'đồ thị DOM',
    ringPercent: 45,
    summary: 'Một trong hai nhánh ghi nhận tín hiệu; chưa có đủ bằng chứng để tạo kết quả hội tụ.',
    bannerLevel: null,
    shouldWarnPage: false,
  },
  NO_CONVERGING_EVIDENCE: {
    level: 'safe',
    badge: 'Chưa thấy hội tụ',
    gaugeText: '✓',
    gaugeMax: 'đồ thị DOM',
    ringPercent: 100,
    summary: 'Hai nhánh hoàn tất; đồ thị chưa ghi nhận tín hiệu hội tụ (đây không phải xác suất an toàn tuyệt đối).',
    bannerLevel: null,
    shouldWarnPage: false,
  },
};

function getRelationGraphDecision(fusionResult = {}) {
  const decision = String(fusionResult?.multimodal_fusion?.decision || '').trim();
  if (!decision || !RELATION_GRAPH_DECISION_POLICY[decision]) return null;
  if (decision === 'NO_CONVERGING_EVIDENCE' && fusionResult?.status !== 'COMPLETED') return null;
  return { decision, ...RELATION_GRAPH_DECISION_POLICY[decision] };
}

function hasCalibratedPhishingDanger(phishingResult, threshold) {
  if (!phishingResult || phishingResult.status !== 'COMPLETED') return false;
  if (isCalibratedScoreType(phishingResult.score_type)
    && Number.isFinite(phishingResult.overall_score)
    && phishingResult.overall_score >= threshold) {
    return true;
  }
  const members = Array.isArray(phishingResult.model_predictions) ? phishingResult.model_predictions : [];
  return members.some(item => (
    item?.status === 'COMPLETED'
    && isCalibratedScoreType(item?.score_type)
    && (String(item?.classification || '').toUpperCase() === 'PHISHING'
      || (Number.isFinite(Number(item?.score)) && Number(item.score) >= threshold))
  ));
}

function selectImagesForScan(media = [], limit = MAX_SCAN_IMAGES) {
  const candidates = (media || [])
    .filter(item => item?.type === 'image' && item.src)
    .map((item, index) => {
      const w = Number(item.width) || 0;
      const h = Number(item.height) || 0;
      const area = w * h;
      const substantial = w >= 96 && h >= 96 ? 1 : 0;
      const hasContext = (item.context_source && item.context_source !== 'NONE') ? 1 : 0;
      const actionLink = item.direct_action_link ? 2 : item.same_action_container ? 1 : 0;
      const loadedScore = item.loaded !== false ? 1 : 0;
      return { item, index, substantial, actionLink, hasContext, loadedScore, area };
    });
  candidates.sort((a, b) => (
    (b.substantial - a.substantial)
    || (b.actionLink - a.actionLink)
    || (b.hasContext - a.hasContext)
    || (b.loadedScore - a.loadedScore)
    || (b.area - a.area)
    || (a.index - b.index)
  ));
  return candidates.slice(0, limit).map(({ item }) => item);
}

// ============================================================
// RING ANIMATION (SVG circle)
// ============================================================
function animateRing(score, level) {
  const ring = document.getElementById('ringFill');
  const val = document.getElementById('gaugeValue');
  const circle = document.getElementById('riskCircle');
  const total = 238.76; // 2 * π * r (r=38)

  // Gradient color per level
  const gradMap = { safe: 'url(#ringGradSafe)', warning: 'url(#ringGradWarn)', danger: 'url(#ringGradDanger)' };
  ring.setAttribute('stroke', gradMap[level] || 'url(#ringGrad)');

  const offset = total - (score / 100) * total;
  setTimeout(() => {
    ring.style.strokeDashoffset = offset;
    circle.className = `risk-score-circle ${level}`;

    let current = 0;
    const step = score / 40;
    const timer = setInterval(() => {
      current = Math.min(current + step, score);
      val.textContent = Math.round(current);
      if (current >= score) clearInterval(timer);
    }, 25);
  }, 80);
}

// ============================================================
// UI CONTROLLER
// ============================================================
const UI = {
  showMainView() {
    document.getElementById('mainView').style.display = 'flex';
    document.getElementById('deepfakeDetailView').style.display = 'none';
    document.getElementById('phishingDetailView').style.display = 'none';
    document.getElementById('settingsView').style.display = 'none';
  },

  showView(viewId) {
    document.getElementById('mainView').style.display = 'none';
    document.getElementById('deepfakeDetailView').style.display = 'none';
    document.getElementById('phishingDetailView').style.display = 'none';
    document.getElementById('settingsView').style.display = 'none';
    document.getElementById(viewId).style.display = 'flex';
  },

  setUrl(url) {
    const el = document.getElementById('currentUrl');
    try {
      const parsed = new URL(url);
      el.textContent = parsed.hostname;
      el.title = parsed.hostname;
      const https = document.getElementById('httpsLabel');
      if (https) {
        https.textContent = parsed.protocol === 'https:' ? 'HTTPS' : 'HTTP';
        https.className = `https-label ${parsed.protocol === 'https:' ? 'secure' : 'insecure'}`;
      }
    } catch {
      el.textContent = 'Trang này không hỗ trợ quét';
      el.title = '';
      const https = document.getElementById('httpsLabel');
      if (https) { https.textContent = 'N/A'; https.className = 'https-label'; }
    }
  },

  setPageInfo(tab) {
    this.setUrl(tab?.url || '');
    const title = document.getElementById('siteTitle');
    if (title) {
      title.textContent = String(tab?.title || '').trim() || 'Chưa có tiêu đề trang';
      title.title = title.textContent;
      State.currentTitle = title.textContent;
    }
  },

  setAnalyzing() {
    const badge = document.getElementById('riskBadge');
    const urlDot = document.getElementById('urlStatusDot');

    badge.textContent = 'Đang kiểm tra';
    badge.title = '';
    badge.className = 'risk-badge';
    document.getElementById('gaugeValue').textContent = '--';
    const gaugeMax = document.getElementById('gaugeMax');
    if (gaugeMax) gaugeMax.textContent = '/ 100';
    document.getElementById('riskStatusDot').className = 'status-dot analyzing';
    document.getElementById('riskStatusText').textContent = 'Đang xem xét trang và nội dung…';
    document.getElementById('riskCard').className = 'risk-card';
    document.getElementById('riskCircle').className = 'risk-score-circle';
    urlDot.className = 'url-status';

    // Reset sub-scores
    document.getElementById('deepfakeSubVal').textContent = '--';
    document.getElementById('phishingSubVal').textContent = '--';
    document.getElementById('deepfakeSubBar').style.width = '0%';
    document.getElementById('phishingSubBar').style.width = '0%';

    // Reset ring
    const ring = document.getElementById('ringFill');
    if (ring) {
      ring.setAttribute('stroke', 'url(#ringGrad)');
      ring.style.strokeDashoffset = '238.76';
    }

    ['deepfake', 'phishing'].forEach(m => {
      document.getElementById(`${m}Status`).innerHTML = '<div class="status-dot analyzing"></div>';
      document.getElementById(`${m}Body`).innerHTML = '<div class="module-idle-state">Đang phân tích...</div>';
    });

    document.getElementById('xaiPanel').style.display = 'none';
  },

  renderOverallResult(deepfakeResult = {}, phishingResult = {}, fusionResult = {}) {
    const branchScore = result => result?.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const df = branchScore(deepfakeResult);
    const ph = branchScore(phishingResult);
    const combined = fusionResult.fusion_score_available === true
      && fusionResult.assessment_status === 'VALIDATED'
      && fusionResult.fusion_validation_status === 'VALIDATED'
      && fusionResult.status === 'COMPLETED'
      && ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(fusionResult.score_type)
      && Number.isFinite(fusionResult.combined_score)
      ? fusionResult.combined_score : null;
    const assessmentStatus = fusionResult.assessment_status || fusionResult.status || 'MODEL_NOT_CONFIGURED';
    const statusLabel = ({
      UNVALIDATED: 'Đánh giá tổng hợp chưa được kiểm định', UNAVAILABLE: 'Đánh giá tổng hợp không khả dụng',
      VALIDATED: 'Đánh giá tổng hợp đã kiểm định', ERROR: 'Lỗi đánh giá tổng hợp',
    })[assessmentStatus] || getPipelineStatusLabel(assessmentStatus);
    const riskCard = document.getElementById('riskCard');
    const badge = document.getElementById('riskBadge');
    const dot = document.getElementById('riskStatusDot');
    const text = document.getElementById('riskStatusText');
    const gaugeMax = document.getElementById('gaugeMax') || document.querySelector('.risk-score-max');
    const circle = document.getElementById('riskCircle');
    const ring = document.getElementById('ringFill');
    const relationGraphPolicy = getRelationGraphDecision(fusionResult);
    const gradMap = { safe: 'url(#ringGradSafe)', warning: 'url(#ringGradWarn)', danger: 'url(#ringGradDanger)' };
    document.getElementById('urlStatusDot').className = 'url-status';
    if (combined !== null) {
      const suppliedLevel = String(fusionResult.risk_level || '').toLowerCase();
      const level = ['safe', 'warning', 'danger'].includes(suppliedLevel) ? suppliedLevel : getRiskLevel(combined);
      const riskLabel = ({ safe: 'Rủi ro thấp', low: 'Rủi ro thấp', warning: 'Cần chú ý', medium: 'Cần chú ý', danger: 'Rủi ro cao', high: 'Rủi ro cao', critical: 'Rủi ro nghiêm trọng' })[suppliedLevel]
        || fusionResult.risk_level || getRiskLabel(combined);
      riskCard.className = `risk-card ${level}`;
      badge.className = `risk-badge ${level}`;
      badge.textContent = riskLabel;
      badge.title = riskLabel;
      document.getElementById('urlStatusDot').className = `url-status ${level}`;
      dot.className = `status-dot ${level}`;
      text.textContent = `${riskLabel}. Hãy xem các dấu hiệu bên dưới để biết thêm.`;
      if (gaugeMax) gaugeMax.textContent = '/ 100';
      animateRing(combined, level);
    } else if (relationGraphPolicy) {
      riskCard.className = `risk-card ${relationGraphPolicy.level}`;
      badge.className = `risk-badge ${relationGraphPolicy.level}`;
      badge.textContent = relationGraphPolicy.badge;
      badge.title = `${relationGraphPolicy.summary} (${statusLabel})`;
      document.getElementById('urlStatusDot').className = `url-status ${relationGraphPolicy.level}`;
      dot.className = `status-dot ${relationGraphPolicy.level}`;
      text.textContent = relationGraphPolicy.summary;
      document.getElementById('gaugeValue').textContent = relationGraphPolicy.gaugeText;
      if (gaugeMax) gaugeMax.textContent = relationGraphPolicy.gaugeMax;
      circle.className = `risk-score-circle ${relationGraphPolicy.level}`;
      if (ring) {
        ring.setAttribute('stroke', gradMap[relationGraphPolicy.level] || 'url(#ringGrad)');
        ring.style.strokeDashoffset = String(238.76 * (1 - relationGraphPolicy.ringPercent / 100));
      }
    } else {
      const completedCount = [df, ph].filter(v => v !== null).length;
      if (completedCount > 0 && ['UNVALIDATED', 'PARTIAL', 'UNAVAILABLE'].includes(assessmentStatus)) {
        riskCard.className = 'risk-card complete';
        badge.className = 'risk-badge complete';
        badge.textContent = completedCount === 2 ? 'Đã phân tích riêng' : 'Xong 1 nhánh';
        badge.title = statusLabel;
        dot.className = 'status-dot complete';
        text.textContent = completedCount === 2
          ? 'Đã kiểm tra xong 2 nhánh độc lập. Xem điểm từng mô-đun bên dưới.'
          : 'Đã kiểm tra xong 1 nhánh khả dụng. Xem chi tiết mô-đun bên dưới.';
        document.getElementById('gaugeValue').textContent = `${completedCount}/2`;
        if (gaugeMax) gaugeMax.textContent = 'nhánh đã quét';
        circle.className = 'risk-score-circle complete';
        if (ring) {
          ring.setAttribute('stroke', 'url(#ringGrad)');
          ring.style.strokeDashoffset = String(238.76 * (1 - completedCount / 2));
        }
      } else {
        riskCard.className = 'risk-card';
        badge.className = 'risk-badge';
        badge.textContent = statusLabel;
        badge.title = statusLabel;
        dot.className = `status-dot ${fusionResult.status === 'PROCESSING' ? 'analyzing' : 'idle'}`;
        text.textContent = fusionResult.overall_assessment?.summary || fusionResult.recommendation || (fusionResult.status === 'PROCESSING' ? 'Đang kiểm tra, vui lòng chờ một chút…' : 'Chưa đủ thông tin để đưa ra đánh giá chung.');
        document.getElementById('gaugeValue').textContent = '--';
        if (gaugeMax) gaugeMax.textContent = '/ 100';
        circle.className = 'risk-score-circle';
        if (ring) ring.style.strokeDashoffset = '238.76';
      }
    }
    for (const [name, score, branchResult] of [['deepfake', df, deepfakeResult], ['phishing', ph, phishingResult]]) {
      const value = document.getElementById(`${name}SubVal`);
      const bar = document.getElementById(`${name}SubBar`);
      if (score === null) {
        value.textContent = getPipelineStatusLabel(branchResult?.status || 'NO_DATA');
        value.className = 'sub-score-val';
        bar.className = 'progress-fill';
        bar.style.background = '';
        bar.style.width = '0%';
      } else {
        const calibrated = isCalibratedScoreType(branchResult?.score_type);
        const branchLevel = getRiskLevel(score);
        value.textContent = score.toFixed(1);
        value.className = calibrated ? `sub-score-val score-${branchLevel}` : 'sub-score-val';
        bar.style.width = `${score}%`;
        bar.className = calibrated ? `progress-fill fill-${branchLevel}` : 'progress-fill';
        bar.style.background = calibrated ? '' : 'var(--indigo)';
      }
    }
  },

  renderSingleBranchResult(name, result) {
    const score = result?.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result?.score_type)
      && Number.isFinite(result?.overall_score) ? result.overall_score : null;
    const label = score === null
      ? `${getPipelineStatusLabel(result?.status || 'MODEL_NOT_CONFIGURED')}${name === 'phishing' && result?.heuristic_analysis ? ' · kiểm tra dấu hiệu cơ bản' : ''}`
      : name === 'phishing' ? 'Riêng trang web' : 'Riêng ảnh & video';
    document.getElementById('riskCard').className = score !== null ? 'risk-card complete' : 'risk-card';
    document.getElementById('riskBadge').className = score !== null ? 'risk-badge complete' : 'risk-badge';
    document.getElementById('riskBadge').textContent = label;
    document.getElementById('riskStatusDot').className = score !== null ? 'status-dot complete' : 'status-dot idle';
    document.getElementById('riskStatusText').textContent = name === 'phishing' && isVerificationInterstitial(State.currentTitle)
      ? 'Trang hiện chỉ hiển thị bước xác minh/bảo vệ. Kết quả có thể không phản ánh trang gốc.'
      : name === 'phishing'
        ? 'Đây là kết quả riêng của trang web, chưa có đánh giá chung.'
        : 'Đây là kết quả riêng của ảnh/video, chưa có đánh giá chung.';
    const gaugeMax = document.getElementById('gaugeMax');
    const ring = document.getElementById('ringFill');
    const circle = document.getElementById('riskCircle');
    if (score !== null) {
      if (gaugeMax) gaugeMax.textContent = '/ 100';
      const calibrated = isCalibratedScoreType(result?.score_type);
      animateRing(score, calibrated ? getRiskLevel(score) : 'complete');
    } else {
      document.getElementById('gaugeValue').textContent = '--';
      if (gaugeMax) gaugeMax.textContent = '/ 100';
      circle.className = 'risk-score-circle';
      if (ring) ring.style.strokeDashoffset = '238.76';
    }
    for (const branch of ['deepfake', 'phishing']) {
      const selected = branch === name;
      const value = document.getElementById(`${branch}SubVal`);
      const bar = document.getElementById(`${branch}SubBar`);
      value.textContent = selected && score !== null ? score.toFixed(0) : selected ? getPipelineStatusLabel(result?.status || 'MODEL_NOT_CONFIGURED') : '--';
      if (selected && score !== null) {
        const calibrated = isCalibratedScoreType(result?.score_type);
        const branchLevel = getRiskLevel(score);
        value.className = calibrated ? `sub-score-val score-${branchLevel}` : 'sub-score-val';
        bar.style.width = `${score}%`;
        bar.className = calibrated ? `progress-fill fill-${branchLevel}` : 'progress-fill';
        bar.style.background = calibrated ? '' : 'var(--indigo)';
      } else {
        value.className = 'sub-score-val';
        bar.className = 'progress-fill';
        bar.style.background = '';
        bar.style.width = '0%';
      }
    }
  },

  renderDeepfakeModule(result = {}) {
    const score = result.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const calibrated = score !== null && isCalibratedScoreType(result.score_type);
    const level = score !== null && calibrated ? getRiskLevel(score) : result.status === 'COMPLETED' ? 'complete' : 'idle';
    const card = document.getElementById('deepfakeCard');
    card.className = `module-card ${level}`;
    document.getElementById('deepfakeStatus').innerHTML = `<div class="status-dot ${result.status === 'PROCESSING' ? 'analyzing' : level}"></div>`;
    const hasHeatmap = (result.items || []).flatMap(item => item.artifacts || []).some(value => typeof value === 'string' && value.startsWith('data:image/jpeg;base64,'));
    const heatmapNote = hasHeatmap ? '<div class="module-extra-note">Có bản đồ Grad-CAM trong chi tiết</div>' : '';
    const barClass = calibrated ? `mini-bar-fill ${getBarClass(score)}` : 'mini-bar-fill';
    const barStyle = calibrated ? `width:${score}%` : `width:${score}%;background:var(--indigo)`;
    document.getElementById('deepfakeCount').textContent = score === null
      ? getPipelineStatusLabel(result.status || 'NO_DATA')
      : `${result.media_count ?? 0} mục · ${result.flagged_count ?? 0} bị gắn cờ${result.status === 'MOCK' ? ' · MOCK' : ''}`;
    document.getElementById('deepfakeBody').innerHTML = score === null
      ? `<div class="module-idle-state">${escapeHtml(result.error || getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>`
      : `<div class="module-score-display"><span class="module-score-val">${score.toFixed(1)}</span><span class="module-score-label">Điểm phân tích / 100 · ${escapeHtml(result.classification || 'chưa phân loại')}</span></div><div class="mini-bar"><div class="${barClass}" style="${barStyle}"></div></div>${heatmapNote}`;
  },

  renderPhishingModule(result = {}) {
    const score = result.status === 'COMPLETED'
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
      && Number.isFinite(result.overall_score) ? result.overall_score : null;
    const heuristic = result.heuristic_analysis;
    const calibrated = score !== null && isCalibratedScoreType(result.score_type);
    const level = score !== null && calibrated ? getRiskLevel(score) : result.status === 'COMPLETED' ? 'complete' : 'idle';
    const barClass = calibrated ? `mini-bar-fill ${getBarClass(score)}` : 'mini-bar-fill';
    const barStyle = calibrated ? `width:${score}%` : `width:${score}%;background:var(--indigo)`;
    document.getElementById('phishingCard').className = `module-card ${level}`;
    document.getElementById('phishingStatus').innerHTML = `<div class="status-dot ${result.status === 'PROCESSING' ? 'analyzing' : level}"></div>`;
    document.getElementById('phishingSignals').textContent = score === null
      ? `${getPipelineStatusLabel(result.status || 'NO_DATA')}${heuristic ? ` · ${result.rule_indicators?.length || 0} dấu hiệu theo luật` : ''}`
      : `${result.signals_count ?? 0} tín hiệu${result.status === 'MOCK' ? ' · MOCK' : ''}`;
    document.getElementById('phishingBody').innerHTML = score === null
      ? `<div class="module-idle-state">${escapeHtml(result.error || getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>${heuristic && Number.isFinite(Number(heuristic.score)) ? `<div class="module-score-display"><span class="module-score-val">${Number(heuristic.score).toFixed(0)}</span><span class="module-score-label">Mức cảnh báo sơ bộ / 100 · ${escapeHtml(heuristic.risk_level || 'tạm thời')}</span></div><div class="empty-detail-desc">${escapeHtml(heuristic.disclaimer || 'Điểm thấp không đủ để kết luận trang an toàn.')}</div>` : ''}`
      : `<div class="module-score-display"><span class="module-score-val">${score.toFixed(1)}</span><span class="module-score-label">Điểm phân tích / 100 · ${escapeHtml(result.classification || 'chưa phân loại')}</span></div><div class="mini-bar"><div class="${barClass}" style="${barStyle}"></div></div>`;
  },

  renderXAI(deepfakeResult, phishingResult, fusionResult = {}) {
    const panel = document.getElementById('xaiPanel');
    if (!State.settings.showXai) {
      panel.style.display = 'none';
      return;
    }

    panel.style.display = 'block';
    const container = document.getElementById('xaiFactors');
    const renderHighlight = (item, fallbackTag) => {
      const badge = formatXaiBadge(item, fallbackTag);
      const evidenceLines = (item.evidence || []).slice(0, 2)
        .map(value => `<div class="signal-desc">${escapeHtml(value)}</div>`).join('');
      return `<div class="xai-factor"><div class="xai-factor-header"><span class="xai-factor-name">${escapeHtml(item.name)}</span>${badge}</div>${evidenceLines}</div>`;
    };

    const dfItems = Array.isArray(deepfakeResult?.explanation?.items) ? deepfakeResult.explanation.items : [];
    const phModelItems = Array.isArray(phishingResult?.model_explanation?.items) ? phishingResult.model_explanation.items : [];
    const phRuleItems = Array.isArray(phishingResult?.rule_explanation?.items) ? phishingResult.rule_explanation.items : [];

    const sortedModelItems = [...phModelItems].sort((a, b) => Math.abs(Number(b.contribution) || 0) - Math.abs(Number(a.contribution) || 0));
    const sortedRuleItems = [...phRuleItems].sort((a, b) => (Number(b.rule_points) || 0) - (Number(a.rule_points) || 0));

    const dfFallbackTag = item => {
      if (!item?.scope) return 'Ảnh & video';
      const scoped = State.mediaItems.find(m => m.id === item.scope) || { id: item.scope };
      return getMediaDisplayName(scoped);
    };

    const highlights = [
      ...dfItems.slice(0, 2).map(item => renderHighlight(item, dfFallbackTag(item))),
      ...sortedRuleItems.slice(0, 2).map(item => renderHighlight(item, 'Quy tắc')),
      ...sortedModelItems.slice(0, 2).map(item => renderHighlight(item, 'AI Trang web')),
    ];

    const totalAvailable = dfItems.length + phModelItems.length + phRuleItems.length;
    const fusionNote = fusionResult?.overall_assessment?.summary || fusionResult?.recommendation;
    const relation = fusionResult?.media_relation || {};
    const joint = fusionResult?.multimodal_fusion;
    const decisionNames = {
      STRUCTURAL_CONVERGENCE: 'Có đường bằng chứng DOM mạnh',
      REVIEW_RELATIONAL_SUPPORT: 'Liên kết DOM cần xem xét',
      BRANCH_CONVERGENCE: 'Hai nhánh cùng cảnh báo; chưa thấy liên kết ảnh–hành động',
      BRANCH_CONVERGENCE_NO_LINKED_ACTION: 'Hai nhánh cùng cảnh báo; chưa thấy liên kết ảnh–hành động',
      NO_JOINT_SUPPORT: 'Chưa đủ tín hiệu ghép cặp',
      SINGLE_MODALITY_SIGNAL: 'Chỉ một modality có tín hiệu',
      NO_CONVERGING_EVIDENCE: 'Chưa có tín hiệu hội tụ',
    };
    const jointRows = (joint?.media_evidence || []).map(item => {
      const score = item.deepfake_score == null ? '' : ` (${escapeHtml(String(item.deepfake_score))}/100)`;
      const graphEdges = (item.evidence_graph?.edges || []).map(edge => `${edge.type}:${edge.evidence}`).join(' → ');
      const action = item.action_text ? ` · “${escapeHtml(String(item.action_text))}”` : '';
      return `<div class="fusion-evidence-row">Ảnh ${escapeHtml(String(item.media_id || ''))}`
        + ` · Deepfake: ${item.deepfake_flag ? 'có cờ' : 'không có cờ'}${score}`
        + ` · Phishing: ${item.page_phishing_flag ? 'có cờ' : 'không có cờ'}`
        + ` · quan hệ DOM: ${escapeHtml(String(item.dom_link || 'không rõ'))} (${escapeHtml(String(item.relation_strength || 'NONE'))})`
        + ` · ngữ cảnh: ${escapeHtml(String(item.context_source || 'NONE'))}`
        + ` · CTA nhạy cảm: ${item.sensitive_action_flag ? 'có' : 'không'}${action}`
        + (graphEdges ? ` · đường bằng chứng: ${escapeHtml(graphEdges)}` : '')
        + ` · kết quả: ${escapeHtml(String(decisionNames[item.decision] || item.decision || 'chưa phân loại'))}</div>`;
    }).join('');
    const jointPanel = joint?.method
      ? `<div class="detail-section multimodal-fusion-card"><div class="detail-section-title">Đồ thị bằng chứng DOM · Deepfake–Phishing</div>`
        + `<div class="module-score-label">${escapeHtml(String(decisionNames[joint.decision] || joint.decision))} · luật phân cấp, không phải xác suất</div>`
        + `<div class="signal-desc">Phishing: ${joint.components?.page_phishing_flag ? 'có tín hiệu' : 'chưa có tín hiệu'}`
        + ` · Deepfake: ${escapeHtml(String(joint.components?.media_completed_count ?? 0))}/${escapeHtml(String(joint.components?.media_results_count ?? 0))} ảnh có kết quả`
        + ` · phương pháp: ${escapeHtml(String(joint.method || 'DOM_RELATION_EVIDENCE_GRAPH_RULES_V1'))}</div>`
        + (jointRows || '<div class="empty-detail-desc">Chưa có ảnh hoàn tất để dựng đường bằng chứng.</div>')
        + `<div class="empty-detail-desc">${escapeHtml(String(joint.limitation || relation.limitation || 'Mức liên kết biểu thị bằng chứng DOM, không phải xác suất hay xác nhận ngữ nghĩa.'))}</div></div>`
      : '';
    const statusParts = [];
    if (!dfItems.length && deepfakeResult?.explanation?.message) {
      statusParts.push(`Ảnh & video: ${deepfakeResult.explanation.message}`);
    }
    if (!phModelItems.length && phishingResult?.model_explanation?.message) {
      statusParts.push(`Trang web (AI): ${phishingResult.model_explanation.message}`);
    }

    const parts = [];
    if (highlights.length) {
      parts.push(highlights.join(''));
    } else if (statusParts.length) {
      parts.push(statusParts.map(msg => `<div class="signal-desc">${escapeHtml(msg)}</div>`).join(''));
    } else {
      parts.push('<div class="empty-detail-desc">Chưa có lý do giải thích từ mô hình.</div>');
    }
    if (fusionNote) {
      parts.push(`<div class="xai-summary-note">${escapeHtml(fusionNote)}</div>`);
    }
    if (jointPanel) parts.push(jointPanel);
    if (totalAvailable > 4) {
      parts.push(`<div class="xai-more-hint">Đang tóm tắt ${Math.min(highlights.length, totalAvailable)}/${totalAvailable} dấu hiệu chính. Bấm “Chi tiết →” ở mỗi thẻ trên để xem đầy đủ.</div>`);
    }
    container.innerHTML = parts.join('');
  },
};

function formatXaiBadge(item, fallbackTag = '') {
  if (Number.isFinite(item?.contribution)) {
    const val = Number(item.contribution);
    return val >= 0
      ? '<span class="xai-tag xai-tag-risk">Tăng nguy cơ</span>'
      : '<span class="xai-tag xai-tag-safe">Ủng hộ an toàn</span>';
  }
  if (item?.explanation_type === 'heuristic_rule' || Number.isFinite(item?.rule_points)) {
    const pts = Number.isFinite(item?.rule_points) ? ` +${item.rule_points}đ` : '';
    return `<span class="xai-tag xai-tag-rule">Dấu hiệu luật${pts}</span>`;
  }
  if (fallbackTag) {
    return `<span class="xai-tag xai-tag-info">${escapeHtml(fallbackTag)}</span>`;
  }
  return '';
}

// ============================================================
// CHROME API SAFE HELPERS (Tương thích cả Extension & Preview)
// ============================================================
async function safeGetActiveTab() {
  try {
    if (typeof chrome !== 'undefined' && chrome.tabs && chrome.tabs.query) {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab && tab.url) return tab;
    }
  } catch (e) {
    console.warn('[AI Web] chrome.tabs not available, using fallback:', e);
  }
  return { id: null, url: '' };
}

async function safeStorageGet(key) {
  try {
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
      return await chrome.storage.local.get(key);
    }
  } catch (e) { }
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : {};
  } catch (e) { return {}; }
}

async function safeStorageSet(data) {
  try {
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
      return await chrome.storage.local.set(data);
    }
  } catch (e) { }
  try {
    for (const [k, v] of Object.entries(data)) {
      localStorage.setItem(k, JSON.stringify(v));
    }
  } catch (e) { }
}

// ============================================================
// DEEPFAKE DETAIL VIEW
// ============================================================
const MAX_SCAN_IMAGES = 10;
const MAX_VIDEO_SECONDS = 120;

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]);
}

function getMediaIndexSuffix(id) {
  const match = /_(\d+)$/.exec(String(id || ''));
  return match ? ` #${Number(match[1]) + 1}` : '';
}

function resolveMediaItem(item) {
  if (!item?.id || !Array.isArray(State.mediaItems)) return item;
  const live = State.mediaItems.find(m => m.id === item.id);
  return live ? { ...live, ...item, alt: item.alt || live.alt, title: item.title || live.title, thumbnail: item.thumbnail || live.thumbnail, src: (item.src && item.src !== item.id) ? item.src : live.src } : item;
}

function getMediaDisplayName(rawItem) {
  const item = resolveMediaItem(rawItem);
  const fallback = item?.type === 'video' || item?.type === 'video_embed' ? 'Video' : 'Ảnh';
  const indexSuffix = getMediaIndexSuffix(item?.id);
  const label = String(item?.alt || item?.title || item?.name || '').trim();
  if (label && !/^(?:https?:)?\/\//i.test(label) && !/^(?:image|img|photo|video|thumbnail|picture)$/i.test(label)) {
    return label;
  }

  let source = String(item?.src || '').trim();
  if (!source || source === item?.id) return `${fallback}${indexSuffix || ''}`;
  try {
    const url = new URL(source, document.baseURI);
    if (url.protocol === 'data:') return `${fallback} nhúng${indexSuffix}`;
    if (url.protocol === 'blob:') return `${fallback} đang phát${indexSuffix}`;
    const wrappedUrl = url.searchParams.get('url') || url.searchParams.get('src');
    if (wrappedUrl && /^https?:\/\//i.test(wrappedUrl)) {
      try { source = new URL(wrappedUrl).pathname; } catch { source = wrappedUrl; }
    } else {
      source = url.pathname;
    }
    const lastSegment = source.split('/').filter(Boolean).pop();
    if (lastSegment) {
      let decoded = lastSegment;
      try { decoded = decodeURIComponent(lastSegment); } catch { /* keep raw */ }
      if (/^[a-f0-9_-]{28,}(?:\.[a-z0-9]+)?$/i.test(decoded)) {
        return `${fallback}${indexSuffix} (${decoded.slice(0, 12)}…)`;
      }
      return decoded;
    }
    return `${url.hostname}${indexSuffix}` || `${fallback}${indexSuffix}`;
  } catch {
    const lastSegment = source.split(/[?#]/, 1)[0].split(/[\\/]/).filter(Boolean).pop();
    return lastSegment || `${fallback}${indexSuffix}`;
  }
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return 'Không rõ thời lượng';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

async function sendPageMessage(tabId, message, pageUrl = State.currentUrl) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) {
    throw new Error('Không thể kết nối tới tab hiện tại để lấy dữ liệu trang.');
  }
  try {
    return await chrome.tabs.sendMessage(tabId, message);
  } catch (firstError) {
    const url = String(pageUrl || '');
    if (/^(chrome|edge|about|devtools|chrome-extension|view-source):/i.test(url)) {
      throw new Error('Chrome chặn extension đọc trang hệ thống. Hãy mở một trang web HTTP/HTTPS rồi thử lại.');
    }
    if (url.startsWith('file://')) {
      throw new Error('Hãy bật “Allow access to file URLs” trong chrome://extensions cho extension này rồi thử lại.');
    }
    if (!chrome.scripting?.executeScript) {
      throw new Error('Content script chưa sẵn sàng. Hãy tải lại trang và extension rồi thử lại.');
    }
    try {
      await chrome.scripting.executeScript({ target: { tabId }, files: ['content/content_script.js'] });
      return await chrome.tabs.sendMessage(tabId, message);
    } catch (injectError) {
      throw new Error(`Không thể đọc nội dung tab. Hãy tải lại trang hoặc kiểm tra quyền truy cập của extension. ${injectError.message || firstError.message || ''}`.trim());
    }
  }
}

async function discoverMedia(sourceTab = null) {
  const tab = sourceTab || (State.scannerTabMode && State.currentTabId && chrome.tabs?.get
    ? await chrome.tabs.get(State.currentTabId) : await safeGetActiveTab());
  State.currentUrl = tab.url || State.currentUrl;
  State.currentTabId = tab.id || null;
  const response = await sendPageMessage(tab.id, { action: 'getMediaItems' }, tab.url);
  const items = Array.isArray(response?.media) ? response.media : [];
  await Promise.all(items.filter(item => item.type === 'video').map(async item => {
    try {
      const metadata = await sendPageMessage(tab.id, { action: 'getVideoMetadata', id: item.id }, tab.url);
      if (metadata?.ok) Object.assign(item, metadata);
    } catch { /* Keep the video listed with unknown duration. */ }
  }));
  return items;
}

async function collectPageScanInput(tab = null) {
  const activeTab = tab || await safeGetActiveTab();
  const payload = await sendPageMessage(activeTab.id, { action: 'getPageScanInput' }, activeTab.url);
  return payload || { url: activeTab.url || State.currentUrl, content: '', dom: {} };
}

async function persistMediaResults() {
  if (!State.currentTabId) return;
  await safeStorageSet({
    [`media_scan_v2_${State.currentTabId}`]: {
      url: State.currentUrl,
      results: Object.fromEntries(State.mediaResults),
      ts: Date.now(),
    },
  });
}

const MEDIA_SCAN_HANDOFF_PREFIX = 'media_scan_handoff_';

async function openPersistentMediaScanner(mode, selectedIds, segment = null) {
  if (typeof chrome === 'undefined' || !chrome.tabs?.create || !chrome.storage?.session) {
    throw new Error('Trình duyệt không hỗ trợ lưu phiên quét qua popup.');
  }
  if (!State.currentTabId || !State.currentUrl) {
    throw new Error('Không xác định được trang nguồn của media đã chọn.');
  }
  const handoffId = globalThis.crypto?.randomUUID?.() || `${Date.now()}_${Math.random().toString(36).slice(2)}`;
  const key = `${MEDIA_SCAN_HANDOFF_PREFIX}${handoffId}`;
  await chrome.storage.session.set({
    [key]: {
      tabId: State.currentTabId,
      url: State.currentUrl,
      mode,
      selectedIds,
      segment,
      createdAt: Date.now(),
    }
  });
  const target = chrome.runtime.getURL(`popup/popup.html?mediaScanHandoff=${encodeURIComponent(handoffId)}`);
  try {
    await chrome.tabs.create({ url: target, active: true });
  } catch (error) {
    await chrome.storage.session.remove(key);
    throw error;
  }
}

async function consumeMediaScanHandoff(handoffId) {
  if (!handoffId || !chrome?.storage?.session) return null;
  const key = `${MEDIA_SCAN_HANDOFF_PREFIX}${handoffId}`;
  const stored = await chrome.storage.session.get(key);
  await chrome.storage.session.remove(key);
  const handoff = stored[key];
  if (!handoff || Date.now() - Number(handoff.createdAt || 0) > 5 * 60 * 1000) return null;
  return handoff;
}

async function getCurrentExtensionTab() {
  const current = await chrome.tabs.getCurrent();
  if (current?.id) return current;
  const [active] = await chrome.tabs.query({ active: true, currentWindow: true });
  return active || null;
}

function setMediaMode(mode) {
  if (State.isScanning) return;
  if (mode === 'video' && State.selectedImages.size) State.selectedImages.clear();
  if (mode === 'image') State.selectedVideo = null;
  State.mediaMode = mode;
  State.mediaFilter = '';
  State.mediaNotice = '';
  renderMediaScanner();
}

function toggleImageSelection(id, checked, inputEl = null) {
  if (State.isScanning) return;
  if (checked && State.selectedImages.size >= MAX_SCAN_IMAGES) {
    if (inputEl) inputEl.checked = false;
    const notice = document.getElementById('mediaLimitMessage');
    if (notice) {
      notice.textContent = 'Bạn chỉ có thể quét tối đa 10 ảnh trong một lần quét. Vui lòng bỏ chọn một ảnh trước khi chọn ảnh khác.';
    } else {
      renderMediaScanner('Bạn chỉ có thể quét tối đa 10 ảnh trong một lần quét. Vui lòng bỏ chọn một ảnh trước khi chọn ảnh khác.');
    }
    return;
  }
  if (checked) {
    State.selectedImages.add(id);
    State.selectedVideo = null;
    State.mediaMode = 'image';
  } else {
    State.selectedImages.delete(id);
  }
  const container = document.getElementById('deepfakeDetailContent');
  const card = inputEl?.closest('.scanner-media-card') || container?.querySelector(`[data-media-id="${CSS.escape(id)}"]`)?.closest('.scanner-media-card');
  const toolbarCount = container?.querySelector('.scanner-toolbar strong');
  const startBtn = document.getElementById('startMediaScan');
  if (card && toolbarCount && startBtn) {
    card.classList.toggle('selected', checked);
    if (inputEl) inputEl.checked = checked;
    toolbarCount.textContent = `Đã chọn ${State.selectedImages.size}/10 ảnh`;
    startBtn.disabled = !State.selectedImages.size;
    const notice = document.getElementById('mediaLimitMessage');
    if (notice && !State.mediaNotice) notice.textContent = '';
    const failedSelectedCount = State.mediaItems.filter(item => item.type === 'image' && State.selectedImages.has(item.id)
      && (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed').length;
    let retryBtn = document.getElementById('retryFailedImages');
    if (failedSelectedCount > 0) {
      if (!retryBtn) {
        retryBtn = document.createElement('button');
        retryBtn.className = 'scanner-retry';
        retryBtn.id = 'retryFailedImages';
        retryBtn.addEventListener('click', () => scanSelectedImages({ retryFailedOnly: true }));
        startBtn.parentElement?.appendChild(retryBtn);
      }
      retryBtn.textContent = `Quét lại ${failedSelectedCount} ảnh lỗi`;
    } else if (retryBtn) {
      retryBtn.remove();
    }
    return;
  }
  renderMediaScanner();
}

function mediaResultStatus(result) {
  if (!result) return 'queued';
  if (result.status === 'MODEL_NOT_CONFIGURED') return 'model_not_configured';
  if (result.status === 'MOCK') return 'mock';
  if (result.status === 'MODEL_ERROR') return 'failed';
  if (result.status === 'NO_DATA') return 'inconclusive';
  if (result.status === 'CANCELLED') return 'cancelled';
  if (result.status === 'PROCESSING') return 'analyzing';
  if (result.status === 'PARTIAL') return 'inconclusive';
  if (result.error && result.deepfake_score == null) return /hủy|cancel/i.test(result.error) ? 'cancelled' : 'failed';
  if (result.error && Number(result.deepfake_score) === 0) return 'failed';
  if (result.face_detected === false) return 'inconclusive';
  if (result.status === 'COMPLETED' && (typeof result.deepfake_score !== 'number' || !Number.isFinite(result.deepfake_score)
    || !['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type))) return 'inconclusive';
  if (result.error) return 'inconclusive';
  return 'completed';
}

const MEDIA_STATUS_LABELS = {
  queued: 'Đang chờ', preparing: 'Đang chuẩn bị', extracting: 'Đang trích xuất frame',
  uploading: 'Đang gửi dữ liệu', analyzing: 'Đang phân tích', completed: 'Hoàn thành',
  failed: 'Thất bại', cancelled: 'Đã hủy', skipped: 'Đã bỏ qua', inconclusive: 'Chưa đủ điều kiện kết luận',
  model_not_configured: 'Chưa cấu hình model', mock: 'MOCK · chỉ kiểm thử',
};

function startMediaElapsedTimer() {
  clearInterval(State.mediaTimer);
  State.mediaStartedAt = Date.now();
  State.mediaTimer = setInterval(() => {
    const el = document.getElementById('mediaElapsed');
    if (el && State.mediaStartedAt) el.textContent = `${((Date.now() - State.mediaStartedAt) / 1000).toFixed(1)} giây`;
  }, 250);
}

function stopMediaElapsedTimer() {
  clearInterval(State.mediaTimer);
  State.mediaTimer = null;
}

function updateImageQueueProgress() {
  const ids = State.mediaQueueIds;
  const completed = ids.filter(id => State.mediaStatuses.get(id) === 'completed').length;
  const inconclusive = ids.filter(id => State.mediaStatuses.get(id) === 'inconclusive').length;
  const failed = ids.filter(id => State.mediaStatuses.get(id) === 'failed').length;
  const cancelled = ids.filter(id => State.mediaStatuses.get(id) === 'cancelled').length;
  const notConfigured = ids.filter(id => State.mediaStatuses.get(id) === 'model_not_configured').length;
  const mocked = ids.filter(id => State.mediaStatuses.get(id) === 'mock').length;
  const active = State.mediaActiveId ? 1 : 0;
  const settled = completed + inconclusive + failed + cancelled + notConfigured + mocked;
  const remaining = Math.max(0, ids.length - settled - active);
  const percent = ids.length ? Math.round((settled / ids.length) * 100) : 0;
  const current = State.mediaActiveId ? State.mediaItems.find(item => item.id === State.mediaActiveId) : null;
  State.mediaProgress = `Đang quét ảnh: ${settled}/${ids.length} đã xử lý · ${completed} hoàn thành · ${inconclusive} chưa kết luận · ${notConfigured} chưa cấu hình model · ${mocked} giả lập · ${current ? `đang xử lý ${getMediaDisplayName(current)}` : 'không có ảnh đang xử lý'} · còn ${remaining} · lỗi ${failed} · ${percent}%${State.mediaStageDetail ? ` · ${State.mediaStageDetail}` : ''}`;
}

function renderMediaScanner(message = '') {
  const container = document.getElementById('deepfakeDetailContent');
  const prevContainerScrollTop = container.scrollTop;
  const prevListScrollTop = container.querySelector('.scanner-list')?.scrollTop ?? 0;
  const prevPageScrollY = window.scrollY;
  const activeMediaId = document.activeElement?.dataset?.mediaId || null;
  const images = State.mediaItems.filter(item => item.type === 'image');
  const videos = State.mediaItems.filter(item => item.type === 'video' || item.type === 'video_embed');
  const activeItems = State.mediaMode === 'image' ? images : videos;
  const video = videos.find(item => item.id === State.selectedVideo);
  const chosenVideoDuration = video && Number.isFinite(video.duration) ? video.duration : 0;
  const videoStartValue = Number.isFinite(State.mediaSegment?.start) ? State.mediaSegment.start : 0;
  const videoEndValue = Number.isFinite(State.mediaSegment?.end) ? State.mediaSegment.end : Math.min(chosenVideoDuration, MAX_VIDEO_SECONDS);
  const failedSelectedCount = images.filter(item => State.selectedImages.has(item.id) &&
    (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed').length;
  const supportedScoreTypes = ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'];
  const itemsMarkup = activeItems.map(item => {
    const selected = State.mediaMode === 'image' ? State.selectedImages.has(item.id) : State.selectedVideo === item.id;
    const result = State.mediaResults.get(item.id);
    const itemStatus = State.mediaStatuses.get(item.id) || mediaResultStatus(result) || 'queued';
    const mediaName = getMediaDisplayName(item);
    const thumb = item.thumbnail ? `<img src="${escapeHtml(item.thumbnail)}" alt="" />` : `<span>${item.type === 'image' ? '\u25a7' : '\u25b6'}</span>`;
    const hasModelScore = result?.status === 'COMPLETED' && supportedScoreTypes.includes(result.score_type)
      && typeof result.deepfake_score === 'number' && Number.isFinite(result.deepfake_score);
    const resultSummary = !result ? '' : hasModelScore
      ? `Kết quả model: ${result.classification || 'đã hoàn tất'} · ${result.deepfake_score.toFixed(1)}/100${result.face_count > 0 ? ` · ${result.face_count} khuôn mặt` : ''}${result.confidence == null ? '' : ` · độ tin cậy ${Number(result.confidence).toFixed(1)}%`}`
      : `${MEDIA_STATUS_LABELS[itemStatus] || itemStatus}: ${result.error || 'Chưa có điểm model.'}`;
    const resultMeta = result ? [
      result.processing_time_ms != null && Number.isFinite(Number(result.processing_time_ms)) ? `${Number(result.processing_time_ms).toFixed(0)} ms` : '',
      result.explanation?.status ? `Giải thích: ${getPipelineStatusLabel(result.explanation.status)}` : '',
    ].filter(Boolean).join(' · ') : '';
    const status = result ? escapeHtml(resultSummary) :
      (item.type === 'video_embed' ? 'Video nhúng chưa được hỗ trợ' : item.type === 'image' && item.loaded === false ? 'Ảnh chưa tải xong' : State.mediaActiveId === item.id ? 'Đang phân tích' : State.isScanning && State.selectedImages.has(item.id) ? 'Đang chờ lượt quét' : 'Sẵn sàng');
    const dimensions = item.type === 'image' ? `${item.width || '?'} x ${item.height || '?'}` : formatDuration(item.duration);
    const searchText = `${item.alt || ''} ${item.src || ''} ${item.id}`.toLowerCase();
    return `<label class="scanner-media-card ${selected ? 'selected' : ''}" data-search="${escapeHtml(searchText)}">
      <input type="checkbox" data-media-id="${escapeHtml(item.id)}" ${selected ? 'checked' : ''} ${(State.isScanning || item.type === 'video_embed') ? 'disabled' : ''} />
      <span class="scanner-thumb">${thumb}</span><span class="scanner-media-copy"><strong title="${escapeHtml(mediaName)}">${escapeHtml(mediaName)}</strong><small>${escapeHtml(MEDIA_STATUS_LABELS[itemStatus] || 'Sẵn sàng')} · ${escapeHtml(dimensions)} · ${status}</small>${resultMeta ? `<small>${escapeHtml(resultMeta)}</small>` : ''}</span>
    </label>`;
  }).join('');
  const completedResults = activeItems.map(item => ({ item, result: State.mediaResults.get(item.id) }))
    .filter(entry => entry.result);
  const resultPanel = completedResults.length ? `<section class="scanner-results" aria-live="polite">
    <h3>Kết quả quét · ${completedResults.length} media</h3>
    ${completedResults.map(({ item, result }) => {
    const validScore = result.status === 'COMPLETED' && supportedScoreTypes.includes(result.score_type)
      && Number.isFinite(result.deepfake_score);
    const scoreView = validScore
      ? `<strong class="scanner-result-score">${escapeHtml(result.classification || 'Kết quả')} · ${Number(result.deepfake_score).toFixed(1)}/100</strong>`
      : `<strong class="scanner-result-state">${escapeHtml(MEDIA_STATUS_LABELS[mediaResultStatus(result)] || result.status || 'Chưa kết luận')}</strong><small>${escapeHtml(result.error || 'Không có điểm phân tích cho media này.')}</small>`;
    const faceViews = (result.face_findings || []).map(face => {
      const faceScore = Number.isFinite(face.deepfake_score) ? `${escapeHtml(face.classification || 'Kết quả')} · ${Number(face.deepfake_score).toFixed(1)}/100` : 'Chưa có điểm';
      const heatmap = (face.artifacts || []).find(value => typeof value === 'string' && value.startsWith('data:image/'));
      const caption = `${getMediaDisplayName(item)} · Mặt ${Number(face.face_index)} · ${faceScore}`;
      return `<div class="scanner-face-result"><strong>Mặt ${Number(face.face_index)} · ${faceScore}</strong><small>Vùng mặt: ${Array.isArray(face.face_bbox) ? face.face_bbox.map(Number).join(', ') : '—'}</small>${heatmap ? `<img class="gradcam-zoomable" src="${escapeHtml(heatmap)}" data-zoom-caption="${escapeHtml(caption)}" alt="Grad-CAM khuôn mặt ${Number(face.face_index)}" title="Bấm để phóng to bản đồ Grad-CAM" />` : ''}</div>`;
    }).join('');
    const xaiItems = (result.explanation?.items || []).map(entry => `<small class="scanner-xai">${escapeHtml(entry.name)}${(entry.evidence || []).length ? `: ${(entry.evidence || []).map(escapeHtml).join(' | ')}` : ''}</small>`).join('');
    const xaiState = result.status === 'MOCK' ? 'Kết quả giả lập, không phải suy luận model.'
      : result.grad_cam_available ? 'Có bản đồ vùng chú ý Grad-CAM (bấm ảnh để phóng to).'
        : 'Không tạo được Grad-CAM cho media này.';
    const techInfo = `<details class="tech-details"><summary>Thông số kỹ thuật</summary><div class="signal-desc">Model: ${escapeHtml(result.model_version || 'chưa xác định')}${validScore ? ' · Điểm tham khảo trên thang 0–100 (chưa hiệu chuẩn).' : ''}</div></details>`;
    const mediaName = getMediaDisplayName(item);
    return `<article class="scanner-result-item"><strong title="${escapeHtml(mediaName)}">${escapeHtml(mediaName)}</strong>${scoreView}<small>${xaiState}</small>${faceViews}${xaiItems}${techInfo}</article>`;
  }).join('')}
  </section>` : '';
  const videoRange = State.mediaMode === 'video' && video && video.type === 'video' ? `
    <div class="scanner-range">
      <label>Thời điểm bắt đầu (giây)<input id="videoStart" type="number" min="0" max="${chosenVideoDuration}" step="1" value="${videoStartValue}" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''} /></label>
      <label>Thời điểm kết thúc (giây)<input id="videoEnd" type="number" min="0" max="${chosenVideoDuration}" step="1" value="${videoEndValue}" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''} /></label>
      <small id="videoRangeSummary"></small>
    </div>` : '';
  container.innerHTML = `<section class="scanner-panel">
    <p class="scanner-intro">Chọn nội dung cần kiểm tra. Ảnh và video chỉ được gửi phân tích sau khi bạn bắt đầu quét.</p>
    <div class="scanner-tabs"><button data-mode="image" class="${State.mediaMode === 'image' ? 'active' : ''}">Ảnh (${images.length})</button><button data-mode="video" class="${State.mediaMode === 'video' ? 'active' : ''}">Video (${videos.length})</button></div>
    <input class="scanner-filter" id="mediaFilter" type="search" placeholder="Lọc theo tên hoặc URL" value="${escapeHtml(State.mediaFilter)}" ${State.isScanning ? 'disabled' : ''} />
    ${State.mediaMode === 'image' ? `<div class="scanner-toolbar"><strong>Đã chọn ${State.selectedImages.size}/10 ảnh</strong><button id="selectAllImages" ${State.isScanning ? 'disabled' : ''}>Chọn ảnh đủ điều kiện</button><button id="clearImages" ${State.isScanning ? 'disabled' : ''}>Bỏ chọn</button></div>` : `<div class="scanner-toolbar"><strong>Đã chọn ${video ? '1 video' : '0/1 video'} · tối đa 120 giây</strong></div>`}
    ${resultPanel}
    <div class="scanner-list">${itemsMarkup || '<p class="scanner-empty">Không tìm thấy ảnh đủ điều kiện trên trang. Ảnh nền CSS, nội dung canvas và ảnh trong iframe có thể không xuất hiện.</p>'}</div>
    ${videoRange}
    <div class="scanner-notice" id="mediaLimitMessage">${escapeHtml(message || State.mediaNotice || (State.mediaMode === 'video' ? (video && !chosenVideoDuration ? 'Chưa đọc được thời lượng hoặc video chưa sẵn sàng. Hãy tải video trên trang rồi thử lại.' : 'Video nhúng, video DRM và nguồn không cho chụp hình sẽ không thể phân tích.') : ''))}</div>
    <div class="scanner-progress" id="mediaProgress">${State.isScanning ? escapeHtml(State.mediaProgress || 'Đang xử lý') : ''}</div>
    ${State.isScanning ? '<div class="scanner-elapsed" id="mediaElapsed"></div>' : ''}
    <div class="scanner-actions">${State.isScanning ? '<button class="scanner-cancel" id="cancelMediaScan">Hủy quét</button>' : `<button class="scanner-start" id="startMediaScan" ${State.mediaMode === 'image' ? (!State.selectedImages.size ? 'disabled' : '') : (!video || !chosenVideoDuration ? 'disabled' : '')}>${State.mediaMode === 'image' ? 'Quét ảnh đã chọn' : 'Quét video đã chọn'}</button>${State.mediaMode === 'image' && failedSelectedCount ? `<button class="scanner-retry" id="retryFailedImages">Quét lại ${failedSelectedCount} ảnh lỗi</button>` : ''}${State.mediaMode === 'video' && video && (State.mediaStatuses.get(video.id) || mediaResultStatus(State.mediaResults.get(video.id))) === 'failed' ? '<button class="scanner-retry" id="retryVideoScan">Quét lại video</button>' : ''}`}</div>
  </section>`;
  const applyMediaFilter = () => {
    container.querySelectorAll('.scanner-media-card').forEach(card => {
      card.hidden = State.mediaFilter ? !card.dataset.search.includes(State.mediaFilter) : false;
    });
  };
  applyMediaFilter();
  container.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => setMediaMode(button.dataset.mode)));
  document.getElementById('mediaFilter')?.addEventListener('input', event => {
    State.mediaFilter = event.target.value.toLowerCase().trim();
    applyMediaFilter();
  });
  container.querySelectorAll('[data-media-id]').forEach(input => input.addEventListener('change', () => {
    const item = activeItems.find(entry => entry.id === input.dataset.mediaId);
    if (State.mediaMode === 'image') toggleImageSelection(input.dataset.mediaId, input.checked, input);
    else if (item?.type === 'video') {
      State.selectedImages.clear();
      State.selectedVideo = input.checked ? input.dataset.mediaId : null;
      renderMediaScanner();
    }
  }));
  document.getElementById('selectAllImages')?.addEventListener('click', () => {
    State.selectedVideo = null;
    const query = State.mediaFilter.toLowerCase().trim();
    const matchingImages = images.filter(item => `${item.alt || ''} ${item.src || ''} ${item.id}`.toLowerCase().includes(query));
    const remainingSlots = MAX_SCAN_IMAGES - State.selectedImages.size;
    const unselectedMatches = matchingImages.filter(item => !State.selectedImages.has(item.id));
    unselectedMatches.slice(0, remainingSlots).forEach(item => State.selectedImages.add(item.id));
    const overflow = unselectedMatches.length > remainingSlots || matchingImages.filter(item => State.selectedImages.has(item.id)).length < matchingImages.length;
    renderMediaScanner(overflow ? `Đã chọn ${State.selectedImages.size}/10 ảnh. Một số ảnh đang lọc chưa được chọn vì giới hạn; ảnh đã chọn trước đó được giữ nguyên.` : '');
  });
  document.getElementById('clearImages')?.addEventListener('click', () => { State.selectedImages.clear(); renderMediaScanner(); });
  document.getElementById('startMediaScan')?.addEventListener('click', () => {
    if (State.mediaMode === 'video') scanSelectedVideo();
    else scanSelectedImages();
  });
  document.getElementById('retryFailedImages')?.addEventListener('click', () => scanSelectedImages({ retryFailedOnly: true }));
  document.getElementById('retryVideoScan')?.addEventListener('click', scanSelectedVideo);
  document.getElementById('cancelMediaScan')?.addEventListener('click', () => State.mediaAbortController?.abort());
  if (State.isScanning) {
    const elapsed = document.getElementById('mediaElapsed');
    if (elapsed && State.mediaStartedAt) elapsed.textContent = `${((Date.now() - State.mediaStartedAt) / 1000).toFixed(1)} giây`;
  }
  if (video) {
    const updateRange = () => {
      const start = Number(document.getElementById('videoStart').value);
      const end = Number(document.getElementById('videoEnd').value);
      const valid = Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end <= chosenVideoDuration && end > start && end - start <= MAX_VIDEO_SECONDS;
      document.getElementById('videoRangeSummary').textContent = `Đoạn chọn: ${formatDuration(start)} – ${formatDuration(end)} (${Math.max(0, end - start)} giây)${valid ? '' : ' · Đoạn phải dài tối đa 120 giây và nằm trong video.'}`;
      const scanButton = document.getElementById('startMediaScan');
      if (scanButton && State.mediaMode === 'video') scanButton.disabled = !valid;
    };
    document.getElementById('videoStart')?.addEventListener('input', updateRange);
    document.getElementById('videoEnd')?.addEventListener('input', updateRange);
    updateRange();
  }
  const newList = container.querySelector('.scanner-list');
  if (newList && prevListScrollTop) newList.scrollTop = prevListScrollTop;
  if (prevContainerScrollTop) container.scrollTop = prevContainerScrollTop;
  if (State.scannerTabMode && prevPageScrollY) window.scrollTo(window.scrollX, prevPageScrollY);
  if (activeMediaId) {
    const focusedInput = [...container.querySelectorAll('[data-media-id]')].find(el => el.dataset.mediaId === activeMediaId);
    focusedInput?.focus({ preventScroll: true });
  }
}

async function scanSelectedImages({ retryFailedOnly = false } = {}) {
  if (State.isScanning || State.mediaMode !== 'image' || State.selectedImages.size > MAX_SCAN_IMAGES || !State.selectedImages.size) return;
  const queue = State.mediaItems.filter(item => State.selectedImages.has(item.id) &&
    (!retryFailedOnly || (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed'));
  if (!queue.length) {
    renderMediaScanner('Không có ảnh lỗi trong lựa chọn để quét lại.');
    return;
  }
  if (!State.scannerTabMode) {
    try {
      await openPersistentMediaScanner('image', queue.map(item => item.id));
    } catch (error) {
      renderMediaScanner(`Không thể mở màn hình quét bền vững: ${error.message}`);
    }
    return;
  }
  if (!confirmRemoteMediaSubmission('các ảnh')) {
    renderMediaScanner('Đã hủy gửi ảnh tới API từ xa.');
    return;
  }
  State.isScanning = true;
  State.mediaAbortController = new AbortController();
  State.mediaSessionId = null;
  State.mediaNotice = '';
  State.mediaQueueIds = queue.map(item => item.id);
  State.mediaStageDetail = '';
  State.mediaActiveId = null;
  State.mediaProgress = 'Đang mở phiên quét trên backend';
  renderMediaScanner();
  try {
    State.mediaSessionId = await ApiService.startMediaSession('image', State.mediaAbortController.signal);
    queue.forEach(item => {
      State.mediaStatuses.set(item.id, 'queued');
      State.mediaResults.delete(item.id);
    });
    startMediaElapsedTimer();
    updateImageQueueProgress();
    await persistMediaResults();
    renderMediaScanner();
    for (const item of queue) {
      if (State.mediaAbortController.signal.aborted) break;
      State.mediaActiveId = item.id;
      State.mediaStatuses.set(item.id, 'preparing');
      updateImageQueueProgress();
      renderMediaScanner();
      let completedItem = false;
      for (let attempt = 0; attempt < 2 && !completedItem; attempt += 1) {
        try {
          State.mediaStatuses.set(item.id, 'analyzing');
          State.mediaStageDetail = `đang gửi ảnh ${State.mediaQueueIds.indexOf(item.id) + 1}/${queue.length}${attempt ? ' · thử lại lần cuối' : ''}`;
          updateImageQueueProgress();
          renderMediaScanner();
          const response = await ApiService.analyzeDeepfake(State.currentUrl, [item], State.mediaAbortController.signal, State.mediaSessionId);
          const result = response.items?.find(entry => entry.id === item.id) || { id: item.id, src: item.src, type: item.type, error: 'Backend không trả kết quả cho media này.' };
          result.processing_time_ms = response.processing_time_ms ?? result.processing_time_ms;
          State.mediaResults.set(item.id, result);
          State.mediaStatuses.set(item.id, mediaResultStatus(result));
          completedItem = true;
          await persistMediaResults();
        } catch (error) {
          if (error.name === 'AbortError') {
            State.mediaStatuses.set(item.id, 'cancelled');
            State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: 'Đã hủy' });
            await persistMediaResults();
            completedItem = true;
          } else if (attempt === 0 && isRetryableScanError(error)) {
            State.mediaStageDetail = `lỗi tạm thời ở ảnh ${State.mediaQueueIds.indexOf(item.id) + 1}/${queue.length} · sẽ thử lại 1 lần`;
            updateImageQueueProgress();
            renderMediaScanner();
            continue;
          } else {
            State.mediaStatuses.set(item.id, 'failed');
            State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: error.message });
            await persistMediaResults();
            completedItem = true;
          }
        }
      }
      State.mediaActiveId = null;
      State.mediaStageDetail = '';
      updateImageQueueProgress();
      renderMediaScanner();
      if (State.mediaAbortController.signal.aborted) break;
    }
    if (State.mediaAbortController.signal.aborted) {
      for (const item of queue) {
        if (!['completed', 'failed', 'inconclusive', 'cancelled'].includes(State.mediaStatuses.get(item.id))) {
          State.mediaStatuses.set(item.id, 'cancelled');
          State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: 'Đã hủy' });
        }
      }
      updateImageQueueProgress();
      await persistMediaResults();
    }
  } catch (error) {
    if (!State.mediaSessionId) {
      State.mediaNotice = `Không thể bắt đầu phiên quét: ${error.message}`;
    } else {
      for (const item of queue) {
        if (!['completed', 'failed', 'inconclusive', 'cancelled'].includes(State.mediaStatuses.get(item.id))) {
          State.mediaStatuses.set(item.id, error.name === 'AbortError' ? 'cancelled' : 'failed');
          State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: error.name === 'AbortError' ? 'Đã hủy' : error.message });
        }
      }
      await persistMediaResults();
    }
  } finally {
    await ApiService.finishMediaSession(State.mediaSessionId);
    State.mediaSessionId = null;
    State.isScanning = false;
    State.mediaActiveId = null;
    State.mediaAbortController = null;
    State.mediaStageDetail = '';
    stopMediaElapsedTimer();
    renderMediaScanner();
  }
}

function waitForScanOperation(operation, signal, timeoutMs, timeoutMessage) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (error, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (error) reject(error);
      else resolve(value);
    };
    const timer = setTimeout(() => finish(new Error(timeoutMessage)), timeoutMs);
    if (signal?.aborted) {
      finish(new DOMException('Đã hủy thao tác.', 'AbortError'));
      return;
    }
    signal?.addEventListener('abort', () => finish(new DOMException('Đã hủy thao tác.', 'AbortError')), { once: true });
    Promise.resolve().then(operation).then(value => finish(null, value)).catch(error => finish(error));
  });
}

async function captureVideoFrameFromPage(tab, video, timestamp, segmentStart, segmentEnd) {
  const frame = await sendPageMessage(tab.id, {
    action: 'captureVideoFrameForAnalysis', id: video.id, timestamp, segmentStart, segmentEnd,
  }, tab.url);
  if (!frame?.ok || !frame.data_url) {
    throw new Error(frame?.error || 'Không thể đọc frame trực tiếp từ video.');
  }
  const bitmap = await createImageBitmap(await (await fetch(frame.data_url)).blob());
  try {
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Không tạo được bộ đệm lọc frame.');
    context.drawImage(bitmap, 0, 0);
    const filter = await YuNetClientFilter.hasFace(context.getImageData(0, 0, canvas.width, canvas.height));
    if (!filter.found) {
      return { timestamp_seconds: frame.timestampSeconds, client_face_found: false, client_filter_ms: filter.elapsedMs };
    }
    return {
      data_url: frame.data_url,
      timestamp_seconds: frame.timestampSeconds,
      client_face_found: true,
      client_filter_ms: filter.elapsedMs,
    };
  } finally {
    bitmap.close();
  }
}

async function scanSelectedVideo() {
  const video = State.mediaItems.find(item => item.id === State.selectedVideo && item.type === 'video');
  if (State.isScanning || !video || !Number.isFinite(video.duration) || video.duration <= 0) return;
  const start = Number(document.getElementById('videoStart')?.value);
  const end = Number(document.getElementById('videoEnd')?.value);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > video.duration || end - start > MAX_VIDEO_SECONDS) {
    renderMediaScanner('Đoạn video phải nằm trong thời lượng video và không vượt quá 120 giây.');
    return;
  }
  if (!State.scannerTabMode) {
    try {
      await openPersistentMediaScanner('video', [video.id], { start, end });
    } catch (error) {
      renderMediaScanner(`Không thể mở màn hình quét bền vững: ${error.message}`);
    }
    return;
  }
  const tab = State.currentTabId && chrome.tabs?.get
    ? await chrome.tabs.get(State.currentTabId) : await safeGetActiveTab();
  if (!tab.id || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) {
    renderMediaScanner('Trình duyệt không cho phép chụp frame từ tab hiện tại.');
    return;
  }
  if (!confirmRemoteMediaSubmission('các frame khuôn mặt được giữ lại')) {
    renderMediaScanner('Đã hủy gửi frame tới API từ xa.');
    return;
  }
  const frameCount = 10;
  State.isScanning = true;
  State.mediaAbortController = new AbortController();
  State.mediaSessionId = null;
  State.mediaNotice = '';
  State.mediaQueueIds = [video.id];
  State.mediaSegment = { start, end };
  startMediaElapsedTimer();
  State.mediaProgress = 'Đang mở phiên quét trên backend';
  renderMediaScanner();
  try {
    State.mediaSessionId = await ApiService.startMediaSession('video', State.mediaAbortController.signal);
    State.mediaStatuses.set(video.id, 'preparing');
    State.mediaResults.delete(video.id);
    await persistMediaResults();
    State.mediaProgress = `Đang chuẩn bị video · đoạn ${formatDuration(start)}–${formatDuration(end)}`;
    renderMediaScanner();
    const frames = [];
    const filterTimes = [];
    let rejectedFrames = 0;
    for (let index = 0; index < frameCount; index += 1) {
      if (State.mediaAbortController.signal.aborted) break;
      const timestamp = start + (end - start) * ((index + 0.5) / frameCount);
      State.mediaStatuses.set(video.id, 'extracting');
      State.mediaProgress = 'Đang đọc frame ' + (index + 1) + '/' + frameCount + ' trực tiếp từ video · có mặt ' + frames.length + ' · bỏ qua ' + rejectedFrames + ' · đoạn ' + formatDuration(start) + '–' + formatDuration(end);
      renderMediaScanner();
      const frame = await waitForScanOperation(
        () => captureVideoFrameFromPage(tab, video, timestamp, start, end),
        State.mediaAbortController.signal,
        25000,
        'Frame ' + (index + 1) + '/10 không phản hồi sau 25 giây. Video có thể bị CORS/DRM chặn hoặc không còn sẵn sàng.',
      );
      if (Number.isFinite(frame.client_filter_ms)) filterTimes.push(frame.client_filter_ms);
      if (frame.client_face_found && frame.data_url) frames.push({ data_url: frame.data_url, timestamp_seconds: frame.timestamp_seconds });
      else rejectedFrames += 1;
      await new Promise(resolve => setTimeout(resolve, 550));
    }
    if (State.mediaAbortController.signal.aborted) {
      State.mediaStatuses.set(video.id, 'cancelled');
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', error: 'Đã hủy quét.' });
      await persistMediaResults();
      return;
    }
    const sortedFilterTimes = [...filterTimes].sort((a, b) => a - b);
    const clientFilterStats = {
      model: 'YuNet 2026may · ONNX Runtime Web WASM',
      runtime_initialization_ms: YuNetClientFilter.initializationMs === null
        ? null : Number(YuNetClientFilter.initializationMs.toFixed(2)),
      sampled_frames: filterTimes.length,
      candidate_frames: frames.length,
      rejected_frames: rejectedFrames,
      mean_ms_per_frame: filterTimes.length ? Number((filterTimes.reduce((sum, value) => sum + value, 0) / filterTimes.length).toFixed(2)) : null,
      p95_ms_per_frame: sortedFilterTimes.length ? Number(sortedFilterTimes[Math.min(sortedFilterTimes.length - 1, Math.ceil(sortedFilterTimes.length * 0.95) - 1)].toFixed(2)) : null,
    };
    if (frames.length < 3) {
      State.mediaStatuses.set(video.id, 'inconclusive');
      State.mediaResults.set(video.id, {
        id: video.id, src: video.src, type: 'video', status: 'NO_DATA',
        error: `YuNet chỉ giữ lại ${frames.length}/10 frame có khuôn mặt; cần ít nhất 3 frame để chuyển lên RetinaFace.`,
        client_filter_stats: clientFilterStats, face_detected: false
      });
      State.mediaNotice = `Không gửi frame lên máy chủ vì chưa đủ 3 ứng viên. Bộ lọc YuNet đã loại ${rejectedFrames} frame không có mặt.`;
      await persistMediaResults();
      return;
    }
    State.mediaStatuses.set(video.id, 'uploading');
    State.mediaProgress = `YuNet giữ ${frames.length}/${frameCount} frame · đang gửi ứng viên cho RetinaFace phía máy chủ · đoạn ${formatDuration(start)}–${formatDuration(end)}`;
    renderMediaScanner();
    const payload = {
      id: video.id,
      src: video.src,
      session_id: State.mediaSessionId,
      duration_seconds: video.duration,
      segment_start_seconds: start,
      segment_end_seconds: end,
      frames,
      client_filter_stats: clientFilterStats,
    };
    let response;
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        response = await ApiService.analyzeVideo(State.currentUrl, payload, State.mediaAbortController.signal);
        break;
      } catch (error) {
        if (attempt === 0 && isRetryableScanError(error)) {
          State.mediaProgress = 'Lỗi mạng tạm thời · đang thử gửi lại 1 lần';
          renderMediaScanner();
          continue;
        }
        throw error;
      }
    }
    State.mediaResults.set(video.id, response.items?.[0] || { id: video.id, src: video.src, type: 'video', error: 'Backend không trả kết quả video.' });
    State.mediaStatuses.set(video.id, mediaResultStatus(State.mediaResults.get(video.id)));
    await persistMediaResults();
  } catch (error) {
    if (!State.mediaSessionId) {
      State.mediaNotice = `Không thể bắt đầu phiên video: ${error.message}`;
    } else {
      State.mediaStatuses.set(video.id, error.name === 'AbortError' ? 'cancelled' : 'failed');
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', error: error.name === 'AbortError' ? 'Đã hủy quét.' : error.message });
      await persistMediaResults();
    }
  } finally {
    try {
      await waitForScanOperation(
        () => sendPageMessage(tab.id, { action: 'restoreVideoAfterCapture', id: video.id }, tab.url),
        null, 5000, 'Không thể khôi phục trạng thái video đúng hạn.',
      );
    } catch { }
    await ApiService.finishMediaSession(State.mediaSessionId);
    State.mediaSessionId = null;
    State.isScanning = false;
    State.mediaActiveId = null;
    State.mediaProgress = '';
    State.mediaAbortController = null;
    State.mediaSegment = null;
    stopMediaElapsedTimer();
    renderMediaScanner();
  }
}

async function restoreMediaScanHandoff(handoffId) {
  const handoff = await consumeMediaScanHandoff(handoffId);
  if (!handoff || !Number.isInteger(handoff.tabId) || !/^https?:\/\//i.test(handoff.url || '')) {
    throw new Error('Phiên chuyển sang màn hình quét đã hết hạn. Hãy chọn media và bắt đầu lại.');
  }
  const sourceTab = await chrome.tabs.get(handoff.tabId);
  if (!sourceTab?.url || sourceTab.url !== handoff.url) {
    throw new Error('Trang nguồn đã thay đổi. Hãy mở lại media scanner trên trang cần quét.');
  }
  State.scannerTabMode = true;
  const scannerTab = await getCurrentExtensionTab();
  State.scannerTabId = scannerTab?.id || null;
  State.currentTabId = sourceTab.id;
  State.currentUrl = sourceTab.url;
  State.mediaMode = handoff.mode === 'video' ? 'video' : 'image';
  State.mediaSegment = handoff.segment || null;
  State.mediaItems = await discoverMedia(sourceTab);
  const currentIds = new Set(State.mediaItems.map(item => item.id));
  if (State.mediaMode === 'image') {
    State.selectedImages = new Set((handoff.selectedIds || []).filter(id => currentIds.has(id)));
  } else {
    State.selectedVideo = currentIds.has(handoff.selectedIds?.[0]) ? handoff.selectedIds[0] : null;
  }
  const cacheKey = `media_scan_v2_${State.currentTabId}`;
  const cached = await safeStorageGet(cacheKey);
  const scan = cached[cacheKey];
  State.mediaResults = new Map(scan?.url === State.currentUrl
    ? Object.entries(scan.results || {}).filter(([id, result]) => currentIds.has(id)
      && State.mediaItems.some(item => item.id === id && item.src === result.src)) : []);
  State.mediaStatuses = new Map([...State.mediaResults].map(([id, result]) => [id, mediaResultStatus(result)]));
  UI.setPageInfo(sourceTab);
  UI.showView('deepfakeDetailView');
  const missing = handoff.selectedIds?.length - (State.mediaMode === 'image' ? State.selectedImages.size : Number(Boolean(State.selectedVideo)));
  renderMediaScanner(missing > 0 ? `${missing} mục đã chọn không còn trên trang nguồn; các mục còn lại sẽ tiếp tục.` : '');
  return (State.mediaMode === 'image' ? State.selectedImages.size > 0 : Boolean(State.selectedVideo));
}

function renderModelPredictions(predictions) {
  if (!Array.isArray(predictions) || predictions.length === 0) return '';
  const rows = predictions.map(model => {
    const score = model.status === 'COMPLETED' && Number.isFinite(Number(model.score))
      ? `${Number(model.score).toFixed(1)}/100 · ${escapeHtml(model.classification || 'đã hoàn tất')}`
      : escapeHtml(getPipelineStatusLabel(model.status || 'NO_DATA'));
    const version = model.model_version ? ` · ${escapeHtml(model.model_version)}` : '';
    const error = model.error ? `<div class="signal-desc">${escapeHtml(model.error)}</div>` : '';
    return `<div class="signal-desc"><strong>${escapeHtml(model.model_name || 'Model')}:</strong> ${score}${version}</div>${error}`;
  }).join('');
  const note = predictions.length > 1
    ? 'Điểm trung bình ensemble chưa được hiệu chuẩn; xem các điểm riêng để so sánh.'
    : 'Điểm model chưa được hiệu chuẩn.';
  return `<div class="model-predictions"><div class="signal-desc"><strong>Kết quả từng model</strong></div>${rows}<div class="signal-desc">${note}</div></div>`;
}

function renderDeepfakeDetail(result) {
  const container = document.getElementById('deepfakeDetailContent');
  if (!result || !Array.isArray(result.items) || result.items.length === 0) {
    const message = result?.error || 'Chọn ảnh hoặc video trên trang để bắt đầu kiểm tra.';
    container.innerHTML = `<div class="empty-detail"><div class="empty-detail-title">${escapeHtml(getPipelineStatusLabel(result?.status || 'NO_DATA'))}</div><div class="empty-detail-desc">${escapeHtml(message)}</div><button class="empty-detail-btn" id="emptyScanDfBtn">Chọn ảnh/video</button></div>`;
    const btn = document.getElementById('emptyScanDfBtn');
    if (btn) btn.addEventListener('click', () => setDeepfakeDetailTab('scanner'));
    return;
  }

  const scoreFor = (status, scoreType, value) => status === 'COMPLETED'
    && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(scoreType)
    && Number.isFinite(value) ? value : null;
  const overallScore = scoreFor(result.status, result.score_type, result.overall_score);
  const explanation = result.explanation || {};
  const explanationRows = (explanation.items || []).map(entry => `
    <div class="signal-item"><div class="signal-info">
      <div class="xai-factor-header"><span class="signal-name">${escapeHtml(entry.name)}</span>${formatXaiBadge(entry)}</div>
      ${(entry.evidence || []).map(value => `<div class="signal-desc">${escapeHtml(value)}</div>`).join('')}
    </div></div>`).join('');
  const mediaItems = result.items.map(rawItem => {
    const item = resolveMediaItem(rawItem);
    const score = scoreFor(item.status, item.score_type, item.deepfake_score);
    const calibratedItem = score !== null && isCalibratedScoreType(item.score_type);
    const meterStyle = calibratedItem ? '' : 'background:var(--indigo)';
    const meterClass = calibratedItem ? `confidence-meter-fill ${getBarClass(score)}` : 'confidence-meter-fill';
    const thumbSrc = item.thumbnail && !String(item.thumbnail).startsWith('img_') ? item.thumbnail : '';
    const icon = thumbSrc
      ? `<img src="${escapeHtml(thumbSrc)}" alt="" />`
      : item.type === 'video'
        ? `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>`
        : `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>`;
    const frames = (item.frame_findings || []).map(frame => {
      const frameScore = scoreFor(frame.status, 'MODEL_SCORE_UNCALIBRATED', frame.score);
      const evidence = (frame.explanation?.items || []).map(entry => `<div class="signal-desc">${escapeHtml(entry.name)}: ${(entry.evidence || []).map(escapeHtml).join(' · ')}</div>`).join('');
      return `<div class="signal-desc">Khung hình ${Number(frame.timestamp_seconds).toFixed(2)} giây · ${escapeHtml(getPipelineStatusLabel(frame.status))}${frameScore === null ? '' : ` · ${frameScore.toFixed(1)}/100 · ${escapeHtml(frame.classification || '')}`}</div>${renderModelPredictions(frame.model_predictions)}${evidence}`;
    }).join('');
    const itemExplanations = (item.explanation?.items || []).map(entry => `<div class="signal-desc"><strong>${escapeHtml(entry.name)}</strong>${(entry.evidence || []).map(value => ` · ${escapeHtml(value)}`).join('')}</div>`).join('');
    const filterStats = item.client_filter_stats;
    const filterStatsView = filterStats ? `<details class="tech-details"><summary>Thông số sàng lọc trên trình duyệt</summary><div class="signal-desc">Sàng lọc YuNet: ${filterStats.mean_ms_per_frame != null && Number.isFinite(Number(filterStats.mean_ms_per_frame)) ? `trung bình ${Number(filterStats.mean_ms_per_frame).toFixed(2)} ms/frame` : 'chưa đo'}; p95 ${filterStats.p95_ms_per_frame != null && Number.isFinite(Number(filterStats.p95_ms_per_frame)) ? `${Number(filterStats.p95_ms_per_frame).toFixed(2)} ms/frame` : 'chưa có'}; khởi tạo ${filterStats.runtime_initialization_ms != null && Number.isFinite(Number(filterStats.runtime_initialization_ms)) ? `${Number(filterStats.runtime_initialization_ms).toFixed(2)} ms` : 'chưa có'}. Chỉ đo thời gian lọc cục bộ, không gồm chụp frame hay gửi mạng.</div></details>` : '';
    const heatmap = (item.artifacts || []).find(value => typeof value === 'string' && value.startsWith('data:image/'));
    const faceBox = Array.isArray(item.face_bbox) && item.face_bbox.length === 4
      ? `<div class="signal-desc">Vùng mặt được xử lý (x₁, y₁, x₂, y₂): ${item.face_bbox.map(Number).join(', ')}</div>` : '';
    const scoreLabel = score === null ? getPipelineStatusLabel(item.status) : `${Array.isArray(item.model_predictions) && item.model_predictions.length > 1 ? 'trung bình các model ' : ''}${score.toFixed(1)}/100 · ${escapeHtml(item.classification || 'Kết quả phân tích')}`;
    const mediaName = getMediaDisplayName(item);
    const heatmapView = heatmap ? `<div class="signal-desc">Bản đồ vùng chú ý Grad-CAM (bấm ảnh để phóng to):</div><img class="gradcam-zoomable" src="${escapeHtml(heatmap)}" data-zoom-caption="${escapeHtml(`${mediaName} · ${scoreLabel}`)}" alt="Bản đồ Grad-CAM" style="display:block;max-width:220px;border-radius:8px;margin:6px 0 10px" />` : '';
    const modelPreds = renderModelPredictions(item.model_predictions);
    const techBlock = (filterStatsView || faceBox || modelPreds)
      ? `<details class="tech-details"><summary>Chi tiết kỹ thuật & từng model</summary>${faceBox}${modelPreds}${filterStatsView ? filterStatsView.replace(/<\/?details[^>]*>|<summary>.*?<\/summary>/g, '') : ''}</details>`
      : '';
    return `<div class="media-item"><div class="media-thumb">${icon}</div><div class="media-info"><div class="media-name" title="${escapeHtml(mediaName)}">${escapeHtml(mediaName)}</div><div class="media-type">${escapeHtml(item.type === 'video' ? 'VIDEO' : 'ẢNH')} · ${scoreLabel}${score === null || item.confidence == null ? '' : ` · độ tin cậy ${Number(item.confidence).toFixed(0)}%`}</div>${score === null ? '' : `<div class="confidence-meter"><div class="${meterClass}" style="width:${score}%;${meterStyle}"></div></div>`}${item.error ? `<div class="signal-desc">${escapeHtml(item.error)}</div>` : ''}${heatmapView}${frames}${itemExplanations}${techBlock}</div><div class="media-score">${score === null ? escapeHtml(getPipelineStatusLabel(item.status)) : score.toFixed(1)}</div></div>`;
  }).join('');
  const hasMultiModelOutput = result.items.some(item => Array.isArray(item.model_predictions) && item.model_predictions.length > 1);
  const summary = overallScore === null
    ? `<div class="empty-detail-desc">${escapeHtml(result.error || 'Lượt quét này chưa có điểm model tổng hợp.')}</div>`
    : `<div class="score-dist"><div class="score-dist-item"><div class="score-dist-val ">${overallScore.toFixed(1)}</div><div class="score-dist-label">${hasMultiModelOutput ? 'Điểm tổng hợp các model / 100' : 'Điểm cao nhất phát hiện được / 100'}</div></div><div class="score-dist-item"><div class="score-dist-val">${result.flagged_count ?? '—'}/${result.media_count}</div><div class="score-dist-label">Mục bị gắn cờ / đã kiểm tra</div></div></div>`;

  container.innerHTML = `
    <div class="detail-section">
      <div class="detail-section-title">Tổng quan ảnh & video · ${escapeHtml(getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>
      ${summary}
      <details class="tech-details"><summary>Thông tin bộ phân tích</summary><div class="signal-desc">Model: ${escapeHtml(result.items[0]?.model_version || result.model_version || 'chưa có thông tin')} · Giải thích: ${escapeHtml(getPipelineStatusLabel(explanation.status || 'NOT_AVAILABLE'))}${explanation.method ? ` · ${escapeHtml(explanation.method)}` : ''}</div></details>
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Nội dung đã kiểm tra (${result.media_count ?? result.items.length})</div>
      ${mediaItems}
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Giải thích kết quả (XAI) · ${escapeHtml(getPipelineStatusLabel(explanation.status || 'NOT_AVAILABLE'))}</div>
      ${explanationRows || `<div class="empty-detail-desc">${escapeHtml(explanation.message || 'Model chưa cung cấp bằng chứng giải thích.')}</div>`}
      ${(explanation.limitations || []).length ? `<details class="tech-details"><summary>Giới hạn diễn giải</summary>${(explanation.limitations || []).map(value => `<div class="signal-desc">${escapeHtml(value)}</div>`).join('')}</details>` : ''}
    </div>`;
}

// PHISHING DETAIL VIEW
// ============================================================
function renderPhishingDetail(result) {
  const container = document.getElementById('phishingDetailContent');
  if (!result) {
    container.innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Trang web chưa được kiểm tra</div><div class="empty-detail-desc">Quay lại màn hình chính và chọn “Kiểm tra trang web” để xem các dấu hiệu đáng chú ý.</div></div>`;
    return;
  }

  const status = result.status || 'MODEL_NOT_CONFIGURED';
  const modelScore = status === 'COMPLETED'
    && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)
    && Number.isFinite(result.overall_score) ? result.overall_score : null;
  const heuristic = result.heuristic_analysis;
  const url = result.url_analysis || {};
  const content = result.content_analysis || {};
  const behavior = result.behavior_analysis || {};
  const esc = value => escapeHtml(String(value ?? ''));
  const levelLabels = { LOW: 'Ít dấu hiệu theo luật', MEDIUM: 'Một số dấu hiệu theo luật', HIGH: 'Nhiều dấu hiệu theo luật', CRITICAL: 'Dấu hiệu theo luật nghiêm trọng' };
  const feedStatusLabels = {
    READY: 'đang hoạt động', NOT_CONFIGURED: 'chưa có dữ liệu cục bộ',
    STALE: 'đã cũ, tạm ngừng đối chiếu', INVALID: 'không hợp lệ, tạm ngừng đối chiếu',
  };
  const modelState = status === 'COMPLETED' && modelScore !== null
    ? `<div class="detail-section"><div class="detail-section-title">Kết quả phân tích</div><div class="score-dist"><div class="score-dist-item"><div class="score-dist-val">${modelScore.toFixed(1)}</div><div class="score-dist-label">Điểm đánh giá / 100</div></div><div class="score-dist-item"><div class="score-dist-val">${esc(result.classification || 'Kết quả phân tích')}</div><div class="score-dist-label">Nhận định</div></div></div><details class="tech-details"><summary>Chi tiết bộ phân tích</summary><div class="signal-desc">Phiên bản: ${esc(result.model_version || 'chưa có thông tin')}</div>${renderModelPredictions(result.model_predictions)}</details></div>`
    : status === 'MOCK'
      ? `<div class="detail-section"><div class="detail-section-title">Trạng thái model · MOCK</div><div class="empty-detail-desc">Chế độ giả lập chỉ phục vụ kiểm thử tích hợp. Kết quả này không phải dự đoán AI thật và không được đưa vào đánh giá tổng hợp.</div></div>`
      : status === 'MODEL_ERROR'
        ? `<div class="detail-section"><div class="detail-section-title">Model gặp lỗi</div><div class="empty-detail-desc">${esc(result.error || 'Bộ kết nối model trả về lỗi.')}. Chưa có điểm model.</div></div>`
        : status === 'PARTIAL'
          ? `<div class="detail-section"><div class="detail-section-title">Phân tích một phần</div><div class="empty-detail-desc">Một số dữ liệu đầu vào hoặc kết quả còn thiếu. Các dấu hiệu chỉ phản ánh dữ liệu thu thập được; chưa có kết luận cuối cùng.</div></div>`
          : `<div class="detail-section"><div class="detail-section-title">Trạng thái model · ${esc(getPipelineStatusLabel(status))}</div><div class="empty-detail-desc">Chưa có kết luận từ model. Trang không được gắn nhãn an toàn hay lừa đảo.</div></div>`;

  const heuristicSection = heuristic
    ? `<div class="detail-section"><div class="detail-section-title">Đánh giá dấu hiệu cơ bản (Heuristic)</div>${Number.isFinite(Number(heuristic.score)) ? `<div class="score-dist"><div class="score-dist-item"><div class="score-dist-val">${Number(heuristic.score).toFixed(0)} / 100</div><div class="score-dist-label">Mức cảnh báo sơ bộ</div></div><div class="score-dist-item"><div class="score-dist-val">${esc(levelLabels[heuristic.risk_level] || heuristic.risk_level || 'Chưa xác định')}</div><div class="score-dist-label">Nhận định tạm thời</div></div></div>` : ''}<div class="signal-desc" style="margin-top:8px">Đối chiếu danh sách lừa đảo công khai: <strong>${esc(feedStatusLabels[heuristic.public_url_feed_status] || heuristic.public_url_feed_status || 'chưa xác định')}</strong>${heuristic.public_url_feed_entries ? ` (${Number(heuristic.public_url_feed_entries).toLocaleString('vi-VN')} địa chỉ)` : ''}.</div><details class="tech-details"><summary>Cách tính & ngưỡng tham khảo</summary><div class="signal-desc">${esc(heuristic.disclaimer || 'Đây là đánh giá sơ bộ từ các dấu hiệu; hãy cân nhắc cùng thông tin khác.')}</div><div class="signal-desc">Ngưỡng tham khảo: vừa ${Number(heuristic.thresholds?.medium ?? 20)}, cao ${Number(heuristic.thresholds?.high ?? 40)}, rất cao ${Number(heuristic.thresholds?.critical ?? 70)} điểm.</div><div class="signal-desc">Phương pháp: ${esc(heuristic.method || 'nhóm dấu hiệu có thể giải thích')}.</div><div class="signal-desc">Cách tính: ${esc(heuristic.calculation || 'điểm trọng số của dấu hiệu, không phải xác suất')}.</div>${heuristic.public_url_feed_updated_at_utc ? `<div class="signal-desc">Cập nhật feed lúc: ${esc(heuristic.public_url_feed_updated_at_utc)}</div>` : ''}</details></div>`
    : `<div class="detail-section"><div class="detail-section-title">Đánh giá theo luật</div><div class="empty-detail-desc">Backend chưa trả về đánh giá heuristic.</div></div>`;

  const indicatorRows = (result.rule_indicators || []).map(item => `
    <div class="signal-item">
      <div class="signal-icon ${item.severity === 'high' || item.severity === 'critical' ? 'signal-high' : 'signal-low'}">!</div>
      <div class="signal-info">
        <div class="signal-name">${esc(item.title)} <span style="color:var(--text-muted)">+${Number(item.points || 0)} điểm · ${esc(item.source)}</span></div>
        <div class="signal-desc">${esc(item.description)}</div>
        ${(item.evidence || []).map(e => `<div class="signal-desc">Bằng chứng: ${esc(e)}</div>`).join('')}
        ${item.recommendation ? `<div class="signal-desc">Khuyến nghị: ${esc(item.recommendation)}</div>` : ''}
      </div>
    </div>`).join('');
  const recommendations = (heuristic?.recommendations || []).map(item => `<li>${esc(item)}</li>`).join('');
  const keywordLabels = { login: 'Ngôn từ đăng nhập', account_verification: 'Xác minh tài khoản', otp: 'Mã OTP / xác thực', banking_payment: 'Ngân hàng / thanh toán', urgency_threat: 'Khẩn cấp / đe dọa', prize_reward: 'Giải thưởng / quà tặng' };
  const matchedKeywords = [];
  const unmatchedKeywords = [];
  for (const [key, item] of Object.entries(content.keyword_categories || {})) {
    const matches = Array.isArray(item?.matches) ? item.matches : [];
    const label = keywordLabels[key] || key;
    if (matches.length) matchedKeywords.push(`<div class="signal-desc"><strong>${esc(label)}:</strong> ${matches.map(esc).join(', ')}</div>`);
    else unmatchedKeywords.push(label);
  }
  const urlRows = [
    ['Độ dài URL', `${Number(url.url_length || 0)} ký tự`], ['Độ dài tên miền', `${Number(url.domain_length || 0)} ký tự`],
    ['Tên miền phụ', `${Number(url.subdomain_count || 0)}${url.subdomains ? ` · ${esc(url.subdomains)}` : ''}`],
    ['Đường dẫn', `${Number(url.path_length || 0)} ký tự · ${Number(url.path_depth || 0)} cấp`],
    ['Tham số truy vấn', Number(url.query_parameter_count || 0)], ['Dấu chấm / gạch nối', `${Number(url.dot_count || 0)} / ${Number(url.hyphen_count || 0)}`],
    ['Tỷ lệ chữ số', `${(Number(url.digit_ratio || 0) * 100).toFixed(1)}%`], ['Tên miền dùng IP', url.is_ip_address ? 'Có' : 'Không'],
    ['HTTPS', url.has_https ? 'Có' : 'Không'], ['Dịch vụ rút gọn URL', url.is_shortener ? 'Có' : 'Không'],
    ['Unicode / punycode', url.has_unicode_or_punycode ? 'Có dấu hiệu' : 'Không phát hiện'],
  ].map(([label, value]) => `<div class="signal-desc"><strong>${esc(label)}:</strong> ${value}</div>`).join('');
  const modelExplanation = result.model_explanation || {};
  const modelEvidence = (modelExplanation.items || []).map(item => `<div class="signal-item"><div class="signal-info"><div class="xai-factor-header"><span class="signal-name">${esc(item.name)}</span>${formatXaiBadge(item)}</div>${(item.evidence || []).map(evidence => `<div class="signal-desc">${esc(evidence)}</div>`).join('')}</div></div>`).join('');
  const modelXaiSection = `<div class="detail-section"><div class="detail-section-title">Giải thích từ AI (XAI) · ${esc(getPipelineStatusLabel(modelExplanation.status || 'NOT_AVAILABLE'))}</div>${modelEvidence || `<div class="empty-detail-desc">${esc(modelExplanation.message || 'Model chưa cung cấp bằng chứng giải thích.')}</div>`}${(modelExplanation.limitations || []).length ? `<details class="tech-details"><summary>Lưu ý & giới hạn XAI</summary>${(modelExplanation.limitations || []).map(value => `<div class="signal-desc">${esc(value)}</div>`).join('')}</details>` : ''}</div>`;
  const redirectState = behavior.redirect_count == null ? 'Trình duyệt chưa ghi nhận' : `${Number(behavior.redirect_count)} lần ghi nhận`;
  const urlDisplay = url.scanned_url || (url.domain ? `${url.has_https ? 'https' : 'http'}://${url.domain}/` : 'Không có URL');
  const verificationNotice = isVerificationInterstitial(State.currentTitle)
    ? '<div class="scanner-notice">Trang hiện chỉ hiển thị bước xác minh hoặc bảo vệ. Kết quả có thể không phản ánh nội dung của trang gốc.</div>'
    : '';

  container.innerHTML = `
    <div class="detail-section">
      <div class="detail-section-title">Trang web · ${esc(getPipelineStatusLabel(status))}</div>
      <div class="signal-desc">URL: ${esc(urlDisplay)}</div>
      <div class="signal-desc">Tên miền đăng ký: ${esc(url.registered_domain || url.domain || 'Không có dữ liệu')}</div>
      ${result.error ? `<div class="signal-desc">Thông tin lỗi: ${esc(result.error)}</div>` : ''}
    </div>
    ${verificationNotice}
    ${modelState}
    ${status === 'COMPLETED' ? '' : renderModelPredictions(result.model_predictions)}
    ${heuristicSection}
    <div class="detail-section">
      <div class="detail-section-title">Dấu hiệu theo luật (${(result.rule_indicators || []).length})</div>
      ${indicatorRows || '<div class="empty-detail-desc">Không có dấu hiệu đáng ngờ nào khớp với bộ luật cơ bản.</div>'}
    </div>
    ${recommendations ? `<div class="detail-section"><div class="detail-section-title">Khuyến nghị</div><ul>${recommendations}</ul></div>` : ''}
    <div class="detail-section">
      <div class="detail-section-title">Biểu mẫu & nội dung trang</div>
      <div class="signal-desc">Biểu mẫu: ${Number(content.form_count || 0)} · biểu mẫu mật khẩu: ${Number(content.password_form_count || 0)} · form gửi ra ngoài: ${Number(behavior.external_form_count || 0)}</div>
      ${matchedKeywords.length ? matchedKeywords.join('') : '<div class="signal-desc">Không phát hiện nhóm từ khóa nhạy cảm nào trên văn bản hiển thị.</div>'}
      <details class="tech-details">
        <summary>Thông số kỹ thuật URL & cấu trúc trang</summary>
        <div class="signal-desc">Tên miền đăng ký: ${esc(url.registered_domain || 'Chưa rõ')} · TLD: ${esc(url.tld || 'Chưa rõ')}</div>
        ${urlRows}
        <div class="signal-desc">Đối chiếu thương hiệu: ${esc(url.brand_match?.match_type || 'Không phát hiện')} ${url.brand_match?.brand ? `(${esc(url.brand_match.brand)})` : ''}</div>
        <div class="signal-desc">Tiêu đề: ${esc(content.title || 'Không có dữ liệu')} · văn bản nhìn thấy: ${Number(content.text_length || 0)} ký tự</div>
        <div class="signal-desc">Liên kết ngoài: ${Number(content.external_link_count || 0)} · mở cửa sổ mới: ${Number(behavior.new_window_link_count || 0)} · script: ${Number(content.script_count || 0)} · iframe: ${Number(content.iframe_count || 0)}</div>
        <div class="signal-desc">Chuyển hướng: ${esc(redirectState)} · meta refresh: ${Number(url.meta_refresh_count || 0)} · cửa sổ bật lên: ${behavior.popup_count == null ? 'Chưa ghi nhận' : Number(behavior.popup_count)}</div>
        ${unmatchedKeywords.length ? `<div class="signal-desc">Nhóm từ khóa không khớp: ${esc(unmatchedKeywords.join(', '))}</div>` : ''}
        <div class="signal-desc">Tên miền ngoài được tham chiếu: ${esc((content.external_link_domains || []).join(', ') || 'Không ghi nhận')}</div>
      </details>
    </div>
    ${modelXaiSection}
  `;
}

// ============================================================
// SCAN FLOW
// ============================================================
function branchResponse(fusion, branchName) {
  const normalized = fusion?.[branchName]?.result;
  const response = normalized?.metadata?.response;
  if (response) return response;
  return {
    success: false, status: fusion?.[branchName]?.status || 'MODEL_ERROR',
    overall_score: null, classification: null, error: fusion?.[branchName]?.error || 'Chưa nhận được phản hồi từ bộ phân tích nhánh.',
    media_count: 0, flagged_count: null, items: [], signals_count: 0, signals: [],
    url_analysis: {}, xai: { factors: [] }, model_version: '',
  };
}

function notifyScanCompleteBadge(tabId, fusion = null, phishingResult = null) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.runtime?.sendMessage) return;
  const heuristic = phishingResult?.heuristic_analysis;
  const phishingThreat = !fusion && phishingResult && (
    String(phishingResult.classification || '').toUpperCase() === 'PHISHING'
    || heuristic?.public_url_feed_match === true
    || heuristic?.risk_level === 'CRITICAL'
    || (Array.isArray(phishingResult.model_predictions)
      && phishingResult.model_predictions.some(m => String(m?.classification || '').toUpperCase() === 'PHISHING'))
  );
  chrome.runtime.sendMessage({
    action: 'scanComplete',
    tabId,
    fusionStatus: fusion?.status || 'NO_DATA',
    multimodalDecision: fusion?.multimodal_fusion?.decision || null,
    phishingDecision: phishingThreat ? 'PHISHING_SIGNAL' : null,
  }).catch(() => { });
}

function scoreImageCandidate(item) {
  const width = Number(item?.width) || 0;
  const height = Number(item?.height) || 0;
  const area = width * height;
  const ratio = height > 0 ? width / height : 1;
  const alt = `${item?.alt || ''} ${item?.src || ''}`.toLowerCase();
  let weight = Math.min(area, 640000);
  if (width >= 120 && height >= 120) weight += 120000;
  if (ratio >= 0.45 && ratio <= 2.2) weight += 80000;
  if (ratio > 4 || ratio < 0.25) weight -= 150000;
  if (/\b(logo|icon|favicon|sprite|badge|emoji)\b/i.test(alt)) weight -= 160000;
  if (/\.svg(\?|$)/i.test(String(item?.src || ''))) weight -= 250000;
  return weight;
}

async function detectFaceInImageUrl(imageUrl, timeoutMs = 1300) {
  if (!imageUrl || /\.svg(\?|$)/i.test(imageUrl)) return 'no_face';
  return new Promise(resolve => {
    let settled = false;
    const done = outcome => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(outcome);
    };
    const timer = setTimeout(() => done('unknown'), timeoutMs);
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = async () => {
      try {
        const w = img.naturalWidth || img.width;
        const h = img.naturalHeight || img.height;
        if (!w || !h) { done('unknown'); return; }
        const scale = Math.min(1, 320 / Math.max(w, h));
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(w * scale));
        canvas.height = Math.max(1, Math.round(h * scale));
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const res = await YuNetClientFilter.hasFace(imageData);
        done(res.found ? 'face' : 'no_face');
      } catch {
        done('unknown');
      }
    };
    img.onerror = () => done('unknown');
    img.src = imageUrl;
  });
}

async function selectSmartScanImages(mediaItems, maxCount = MAX_SCAN_IMAGES) {
  const rankedByDom = selectImagesForScan(mediaItems, (mediaItems || []).length);
  const candidates = rankedByDom
    .filter(item => item.loaded !== false && !/\.svg(\?|$)/i.test(String(item.src || '')));
  if (!candidates.length) return [];

  const pool = candidates.slice(0, 15);
  const faceCandidates = [];
  const unknownCandidates = [];
  const noFaceCandidates = [];
  const budgetDeadline = Date.now() + 4500;

  for (const item of pool) {
    if (faceCandidates.length >= maxCount || Date.now() > budgetDeadline) {
      if (faceCandidates.length < maxCount) unknownCandidates.push(item);
      continue;
    }
    const status = await detectFaceInImageUrl(item.src);
    if (status === 'face') faceCandidates.push(item);
    else if (status === 'unknown') unknownCandidates.push(item);
    else noFaceCandidates.push(item);
  }

  const chosen = [...faceCandidates, ...unknownCandidates];
  if (!chosen.length) chosen.push(...noFaceCandidates.slice(0, Math.min(3, noFaceCandidates.length)));
  return chosen.slice(0, maxCount).map(item => ({ ...item }));
}

function syncPageWarningBanner(tabId, pageUrl, phishingResult = null, fusionResult = null) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) return;
  const threshold = Number(State.settings.riskThreshold) || CONFIG.RISK_THRESHOLD;
  let domain = '';
  try { domain = new URL(pageUrl).hostname; } catch { domain = ''; }

  const relationGraphPolicy = getRelationGraphDecision(fusionResult);
  const relationGraphIntervention = Boolean(relationGraphPolicy?.shouldWarnPage);

  const phCalibratedDanger = hasCalibratedPhishingDanger(phishingResult, threshold);

  const heuristic = phishingResult?.heuristic_analysis;
  const feedHit = heuristic?.public_url_feed_match === true;
  const heuristicCritical = heuristic && (heuristic.risk_level === 'CRITICAL'
    || (Number.isFinite(Number(heuristic.score)) && Number(heuristic.score) >= threshold));

  if (relationGraphIntervention || phCalibratedDanger || feedHit || heuristicCritical) {
    const scoreText = relationGraphIntervention
      ? `${relationGraphPolicy.badge} (đồ thị DOM)`
      : phCalibratedDanger
        ? `${Number(phishingResult.overall_score).toFixed(0)}/100`
        : `${Number(heuristic.score).toFixed(0)}/100 (sơ bộ)`;
    const level = (feedHit || phCalibratedDanger || heuristicCritical || relationGraphPolicy?.bannerLevel === 'danger')
      ? 'danger' : 'warning';
    const title = relationGraphIntervention
      ? 'Cảnh báo theo đồ thị bằng chứng DOM'
      : 'Cảnh báo rủi ro trang web';
    const summary = feedHit
      ? 'Địa chỉ trang khớp với danh sách trang lừa đảo công khai. Không nên nhập mật khẩu, mã OTP hay thông tin thanh toán.'
      : relationGraphIntervention
        ? relationGraphPolicy.summary
        : 'Phát hiện nhiều dấu hiệu rủi ro cao trên trang này. Hãy kiểm tra kỹ tên miền trước khi đăng nhập hoặc giao dịch.';
    chrome.tabs.sendMessage(tabId, {
      action: 'showWarningBanner',
      payload: { level, title, domain, scoreText, summary },
    }).catch(() => { });
  } else {
    chrome.tabs.sendMessage(tabId, { action: 'hideWarningBanner' }).catch(() => { });
  }
}

function loadAndRenderMediaScanner() {
  State.mediaNotice = '';
  discoverMedia().then(async items => {
    State.mediaItems = items;
    const cacheKey = State.currentTabId ? `media_scan_v2_${State.currentTabId}` : null;
    const cached = cacheKey ? await safeStorageGet(cacheKey) : {};
    const scan = cacheKey ? cached[cacheKey] : null;
    const cachedResults = scan?.url === State.currentUrl ? Object.entries(scan.results || {}) : [];
    State.mediaResults = new Map(cachedResults.filter(([id, result]) => items.some(item => item.id === id && item.src === result.src)));
    State.selectedImages.clear();
    State.selectedVideo = null;
    State.mediaMode = 'image';
    State.mediaFilter = '';
    renderMediaScanner();
  }).catch(error => {
    State.mediaItems = [];
    renderMediaScanner(`Không thể lấy danh sách media: ${error.message}`);
  });
}

function setDeepfakeDetailTab(tabName) {
  State.deepfakeDetailTab = tabName === 'report' ? 'report' : 'scanner';
  const subtabs = document.getElementById('deepfakeSubtabs');
  if (subtabs) {
    subtabs.style.display = State.scannerTabMode ? 'none' : 'flex';
    subtabs.querySelectorAll('[data-df-tab]').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.dfTab === State.deepfakeDetailTab);
    });
  }
  if (State.deepfakeDetailTab === 'report') {
    renderDeepfakeDetail(State.results?.deepfake || null);
  } else {
    loadAndRenderMediaScanner();
  }
}

function openDeepfakeDetail({ preferReport = false } = {}) {
  if (!State.settings.enableDeepfake) {
    const subtabs = document.getElementById('deepfakeSubtabs');
    if (subtabs) subtabs.style.display = 'none';
    document.getElementById('deepfakeDetailContent').innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Tính năng đang tắt</div><div class="empty-detail-desc">Bạn đã tắt mục “Kiểm tra ảnh & video” trong Cài đặt.</div><button class="empty-detail-btn" id="openSettingsFromDf">Mở Cài đặt</button></div>`;
    document.getElementById('openSettingsFromDf')?.addEventListener('click', () => UI.showView('settingsView'));
    UI.showView('deepfakeDetailView');
    return;
  }
  const hasReport = Boolean(State.results?.deepfake && Array.isArray(State.results.deepfake.items) && State.results.deepfake.items.length > 0);
  setDeepfakeDetailTab(preferReport && hasReport ? 'report' : 'scanner');
  UI.showView('deepfakeDetailView');
}

async function runScan() {
  if (State.isScanning) return;
  if (!State.settings.enableDeepfake && !State.settings.enablePhishing) {
    document.getElementById('riskStatusText').textContent = 'Cả hai tính năng kiểm tra đang bị tắt trong Cài đặt.';
    return;
  }
  if (!State.settings.enableDeepfake && State.settings.enablePhishing) {
    await runPhishingOnly();
    return;
  }
  if (State.settings.enableDeepfake && !State.settings.enablePhishing) {
    openDeepfakeDetail({ preferReport: false });
    return;
  }
  State.isScanning = true;
  const btn = document.getElementById('scanBtn');
  btn.disabled = true;
  btn.classList.add('scanning');
  btn.querySelector('span').textContent = 'Đang kiểm tra trang…';
  UI.setAnalyzing();
  let activeTabId = null;
  try {
    const tab = await safeGetActiveTab();
    State.currentUrl = tab.url || '';
    State.currentTabId = tab.id || null;
    activeTabId = tab.id || null;
    UI.setPageInfo(tab);
    if (!/^https?:\/\//i.test(State.currentUrl)) throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
    const [media, pageData] = await Promise.all([discoverMedia(), collectPageScanInput(tab)]);
    State.mediaItems = media;
    document.getElementById('riskStatusText').textContent = 'Đang sàng lọc ảnh phù hợp trên trang…';
    const images = (await selectSmartScanImages(media, MAX_SCAN_IMAGES)).map(selected => {
      const source = media.find(item => item.id === selected.id) || selected || {};
      return {
        id: selected.id,
        src: selected.src,
        type: selected.type,
        width: selected.width,
        height: selected.height,
        context_text: source.context_text || source.alt || '',
        context_source: source.context_source || 'NONE',
        action_text: source.action_text || '',
        dom_relation: source.dom_relation || 'NONE',
        dom_container_type: source.dom_container_type || 'none',
        direct_action_link: Boolean(source.direct_action_link),
        same_action_container: Boolean(source.same_action_container),
      };
    });
    document.getElementById('riskStatusText').textContent = 'Đang gửi dữ liệu tới dịch vụ phân tích…';
    const fusion = await ApiService.analyzeFusion(State.currentUrl, images, pageData);
    const deepfakeResult = branchResponse(fusion, 'deepfake');
    const phishingResult = branchResponse(fusion, 'phishing');
    State.results = { deepfake: deepfakeResult, phishing: phishingResult, fusion };
    UI.renderOverallResult(deepfakeResult, phishingResult, fusion);
    UI.renderDeepfakeModule(deepfakeResult);
    UI.renderPhishingModule(phishingResult);
    UI.renderXAI(deepfakeResult, phishingResult, fusion);
    renderDeepfakeDetail(deepfakeResult);
    renderPhishingDetail(phishingResult);
    const storedState = JSON.parse(JSON.stringify(State.results));
    storedState.phishing = redactPhishingResultForStorage(storedState.phishing);
    const storedBranchResponse = storedState.fusion?.phishing?.result?.metadata?.response;
    if (storedBranchResponse) {
      storedState.fusion.phishing.result.metadata.response = redactPhishingResultForStorage(storedBranchResponse);
    }
    const mediaMeta = media.slice(0, 30).map(({ id, alt, title, type, src, thumbnail }) => ({
      id, alt, title, type,
      src: String(src || '').startsWith('data:') ? '' : src,
      thumbnail: String(thumbnail || '').startsWith('data:') ? '' : thumbnail,
    }));
    const storedPage = buildSafePagePayload(State.currentUrl);
    await safeStorageSet({
      [`result_v2_${tab.id}`]: {
        ...storedState, media_meta: mediaMeta, url: storedPage.url,
        url_metrics: storedPage.dom.page_url_metrics, ts: Date.now()
      },
    });
    notifyScanCompleteBadge(tab.id, fusion, phishingResult);
    syncPageWarningBanner(tab.id, State.currentUrl, phishingResult, fusion);
  } catch (error) {
    console.error('[AI Web] Full scan failed:', error);
    const failureStatus = error.status === 422 ? 'NO_DATA' : 'MODEL_ERROR';
    const failedBranch = { status: failureStatus, overall_score: null, error: error.message, items: [], signals: [], xai: { factors: [] } };
    State.results = { deepfake: failedBranch, phishing: failedBranch, fusion: { status: failureStatus, recommendation: error.message } };
    UI.renderOverallResult(failedBranch, failedBranch, State.results.fusion);
    UI.renderDeepfakeModule(failedBranch);
    UI.renderPhishingModule(failedBranch);
    notifyScanCompleteBadge(activeTabId, null);
  } finally {
    State.isScanning = false;
    btn.disabled = false;
    btn.classList.remove('scanning');
    btn.querySelector('span').textContent = getScanButtonLabel(State.scanMode);
  }
}

async function runPhishingOnly() {
  if (State.isScanning) return;
  if (!State.settings.enablePhishing) {
    document.getElementById('riskStatusText').textContent = 'Tính năng kiểm tra trang web đang bị tắt trong Cài đặt.';
    return;
  }
  State.isScanning = true;
  const button = document.getElementById('scanBtn');
  if (button) button.disabled = true;
  if (button) { button.classList.add('scanning'); button.querySelector('span').textContent = 'Đang phân tích website…'; }
  document.getElementById('riskBadge').textContent = 'Đang kiểm tra';
  document.getElementById('riskStatusDot').className = 'status-dot analyzing';
  document.getElementById('riskStatusText').textContent = 'Đang xem xét địa chỉ và nội dung trang…';
  document.getElementById('phishingStatus').innerHTML = '<div class="status-dot analyzing"></div>';
  document.getElementById('phishingBody').innerHTML = '<div class="module-idle-state">Đang phân tích…</div>';
  try {
    const tab = await safeGetActiveTab();
    State.currentUrl = tab.url || '';
    State.currentTabId = tab.id || null;
    UI.setPageInfo(tab);
    if (!/^https?:\/\//i.test(State.currentUrl)) throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');
    const pageData = await collectPageScanInput(tab);
    const result = await ApiService.analyzePhishing(State.currentUrl, pageData.content || '', (() => { const dom = { ...(pageData.dom || {}) }; delete dom.page_text; return dom; })(), pageData.html_snapshot || '');
    State.results = { ...(State.results || {}), phishing: result, fusion: null };
    UI.renderPhishingModule(result);
    UI.renderSingleBranchResult('phishing', result);
    UI.renderXAI(State.results.deepfake, result, {});
    renderPhishingDetail(result);
    if (tab.id) {
      const storedPage = buildSafePagePayload(State.currentUrl);
      await safeStorageSet({
        [`result_v2_${tab.id}`]: {
          deepfake: State.results.deepfake || null,
          phishing: redactPhishingResultForStorage(result),
          fusion: null,
          url: storedPage.url,
          url_metrics: storedPage.dom.page_url_metrics,
          ts: Date.now(),
        },
      });
      notifyScanCompleteBadge(tab.id, null, result);
      syncPageWarningBanner(tab.id, State.currentUrl, result, null);
    }
  } catch (error) {
    const failed = { status: error.status === 422 ? 'NO_DATA' : 'MODEL_ERROR', error: error.message, signals: [], items: [] };
    UI.renderPhishingModule(failed);
    UI.renderSingleBranchResult('phishing', failed);
    document.getElementById('phishingDetailContent').innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Quét không thành công</div><div class="empty-detail-desc">${escapeHtml(error.message)}</div></div>`;
  } finally {
    State.isScanning = false;
    if (button) { button.disabled = false; button.classList.remove('scanning'); button.querySelector('span').textContent = getScanButtonLabel(State.scanMode); }
  }
}

// ============================================================
// BACKEND HEALTH CHECK
// ============================================================
function syncDeepfakeDetectorOptions(health) {
  const select = document.getElementById('deepfakeDetector');
  if (!select) return;
  const configured = Array.isArray(health?.model?.configured_models)
    ? health.model.configured_models.filter(name => typeof name === 'string' && name.trim())
    : [];
  if (!configured.length) return;

  const requested = State.settings.deepfakeDetector || select.value;
  const fallback = health.model.default_detector || configured[0];
  const labels = {
    dinov2_frequency: 'DINOv2 ViT-B/14 + DCT · seed 42',
    xception_frequency_v2: 'Xception + DCT',
    resnet18_best_model: 'ResNet18 · best_model.pth',
  };
  select.replaceChildren();
  configured.forEach(name => {
    const option = document.createElement('option');
    option.value = name;
    option.textContent = labels[name] || name;
    select.appendChild(option);
  });
  select.value = configured.includes(requested) ? requested
    : configured.includes(fallback) ? fallback : configured[0];
  State.settings.deepfakeDetector = select.value;
}

async function checkBackend() {
  const dot = document.getElementById('backendDot');
  const status = document.getElementById('backendStatus');

  try {
    const health = await ApiService.checkHealth(State.settings.apiEndpoint);
    syncDeepfakeDetectorOptions(health);
    dot.className = 'model-dot connected';
    const modules = health.modules || {};
    const describe = item => item?.loaded ? 'Sẵn sàng' : 'Chưa sẵn sàng';
    status.textContent = 'Đã kết nối';
    status.title = `Ảnh & video: ${describe(modules.deepfake)} · Trang web: ${describe(modules.phishing)}`;
    document.getElementById('deepfakeModelName').textContent = describe(modules.deepfake);
    document.getElementById('phishingModelName').textContent = describe(modules.phishing);
  } catch {
    dot.className = 'model-dot';
    status.textContent = 'Chưa kết nối dịch vụ';
    status.title = 'Kiểm tra địa chỉ máy chủ trong phần Cài đặt.';
    document.getElementById('deepfakeModelName').textContent = 'Chưa kết nối dịch vụ';
    document.getElementById('phishingModelName').textContent = 'Chưa kết nối dịch vụ';
  }
}

// ============================================================
// SETTINGS
// ============================================================
function applyModuleSettings() {
  const dfEnabled = Boolean(State.settings.enableDeepfake);
  const phEnabled = Boolean(State.settings.enablePhishing);
  const fullBtn = document.getElementById('fullScanMode');
  const phBtn = document.getElementById('phishingScanMode');
  const dfBtn = document.getElementById('deepfakeScanMode');
  const scanBtn = document.getElementById('scanBtn');
  if (fullBtn) fullBtn.disabled = !(dfEnabled && phEnabled);
  if (phBtn) phBtn.disabled = !phEnabled;
  if (dfBtn) dfBtn.disabled = !dfEnabled;

  if (!dfEnabled && !phEnabled) {
    if (scanBtn) {
      scanBtn.disabled = true;
      scanBtn.querySelector('span').textContent = 'Đã tắt kiểm tra trong Cài đặt';
    }
    return;
  }
  if (scanBtn && !State.isScanning) scanBtn.disabled = false;
  let targetMode = State.scanMode;
  if (targetMode === 'full' && !(dfEnabled && phEnabled)) {
    targetMode = phEnabled ? 'phishing' : 'deepfake';
  } else if (targetMode === 'phishing' && !phEnabled) {
    targetMode = dfEnabled ? 'deepfake' : 'phishing';
  } else if (targetMode === 'deepfake' && !dfEnabled) {
    targetMode = phEnabled ? 'phishing' : 'deepfake';
  }
  State.scanMode = targetMode;
  for (const button of document.querySelectorAll('.scan-mode')) {
    const selected = button.dataset.mode === targetMode && !button.disabled;
    button.classList.toggle('selected', selected);
    button.setAttribute('aria-pressed', String(selected));
  }
  if (scanBtn && !State.isScanning) {
    scanBtn.querySelector('span').textContent = getScanButtonLabel(targetMode);
  }
}

async function loadSettings() {
  const stored = await safeStorageGet('deepguard_settings');
  if (stored.deepguard_settings) {
    Object.assign(State.settings, stored.deepguard_settings);
  }

  document.getElementById('apiEndpoint').value = State.settings.apiEndpoint;
  document.getElementById('deepfakeDetector').value = State.settings.deepfakeDetector;
  document.getElementById('toggleDeepfake').checked = State.settings.enableDeepfake;
  document.getElementById('togglePhishing').checked = State.settings.enablePhishing;
  document.getElementById('toggleAutoScan').checked = false;
  document.getElementById('toggleAutoScan').disabled = true;
  document.getElementById('toggleAutoScan').title = 'Tính năng này hiện chưa khả dụng.';
  document.getElementById('toggleXai').checked = State.settings.showXai;
  document.getElementById('riskThreshold').value = State.settings.riskThreshold;
  document.getElementById('thresholdVal').textContent = State.settings.riskThreshold;
  applyModuleSettings();
}

async function saveSettings() {
  State.settings = {
    apiEndpoint: document.getElementById('apiEndpoint').value.trim() || CONFIG.API_BASE_URL,
    enableDeepfake: document.getElementById('toggleDeepfake').checked,
    enablePhishing: document.getElementById('togglePhishing').checked,
    autoScan: false,
    showXai: document.getElementById('toggleXai').checked,
    riskThreshold: parseInt(document.getElementById('riskThreshold').value, 10) || CONFIG.RISK_THRESHOLD,
    deepfakeDetector: document.getElementById('deepfakeDetector').value || State.settings.deepfakeDetector,
  };
  await safeStorageSet({ deepguard_settings: State.settings });
  applyModuleSettings();
  if (State.results) {
    if (State.results.fusion) {
      UI.renderOverallResult(State.results.deepfake, State.results.phishing, State.results.fusion);
      UI.renderDeepfakeModule(State.results.deepfake);
      UI.renderPhishingModule(State.results.phishing);
      notifyScanCompleteBadge(State.currentTabId, State.results.fusion, State.results.phishing);
      syncPageWarningBanner(State.currentTabId, State.currentUrl, State.results.phishing, State.results.fusion);
    } else if (State.results.phishing) {
      UI.renderPhishingModule(State.results.phishing);
      UI.renderSingleBranchResult('phishing', State.results.phishing);
      notifyScanCompleteBadge(State.currentTabId, null, State.results.phishing);
      syncPageWarningBanner(State.currentTabId, State.currentUrl, State.results.phishing, null);
    }
    UI.renderXAI(State.results.deepfake, State.results.phishing, State.results.fusion || {});
  }

  const btn = document.getElementById('saveSettingsBtn');
  btn.textContent = '✓ Đã lưu!';
  setTimeout(() => { btn.textContent = 'Lưu cài đặt'; }, 1500);
}

// ============================================================
// EVENT LISTENERS
// ============================================================
const MEDIA_SCAN_HANDOFF_ID = new URLSearchParams(window.location.search).get('mediaScanHandoff');
if (MEDIA_SCAN_HANDOFF_ID) document.documentElement.classList.add('scanner-tab');

document.addEventListener('DOMContentLoaded', async () => {
  await loadSettings();
  // Health status should not delay opening or interacting with the popup.
  void checkBackend();
  let pendingPersistentScan = false;

  let hasCachedResult = false;
  if (MEDIA_SCAN_HANDOFF_ID) {
    try {
      pendingPersistentScan = await restoreMediaScanHandoff(MEDIA_SCAN_HANDOFF_ID);
    } catch (error) {
      State.scannerTabMode = true;
      const scannerTab = await getCurrentExtensionTab();
      State.scannerTabId = scannerTab?.id || null;
      State.mediaItems = [];
      UI.showView('deepfakeDetailView');
      renderMediaScanner(error.message);
    }
  } else {
    // Khởi tạo tab hiện tại; scan handoff mở UI riêng trong tab extension.
    try {
      const tab = await safeGetActiveTab();
      if (tab?.url) {
        State.currentUrl = tab.url;
        State.currentTabId = tab.id || null;
        UI.setPageInfo(tab);

        // Load cache nếu có
        const cached = await safeStorageGet(`result_v2_${tab.id}`);
        const result = cached[`result_v2_${tab.id}`];
        const currentPage = /^https?:\/\//i.test(tab.url) ? buildSafePagePayload(tab.url) : null;
        const cacheUrl = currentPage?.url || tab.url;
        const sameUrlShape = currentPage && JSON.stringify(result?.url_metrics) === JSON.stringify(currentPage.dom.page_url_metrics);
        if (result && result.url === cacheUrl && sameUrlShape && (Date.now() - result.ts) < 300000) {
          if (Array.isArray(result.media_meta) && !State.mediaItems.length) {
            State.mediaItems = result.media_meta;
          }
          State.results = result;
          hasCachedResult = true;
          if (result.fusion) {
            UI.renderOverallResult(result.deepfake, result.phishing, result.fusion);
            UI.renderDeepfakeModule(result.deepfake);
            UI.renderPhishingModule(result.phishing);
            UI.renderXAI(result.deepfake, result.phishing, result.fusion);
            renderDeepfakeDetail(result.deepfake);
            renderPhishingDetail(result.phishing);
          } else if (result.phishing) {
            UI.renderPhishingModule(result.phishing);
            UI.renderSingleBranchResult('phishing', result.phishing);
            UI.renderXAI(result.deepfake, result.phishing, {});
            renderPhishingDetail(result.phishing);
          }
          document.getElementById('scanBtn').querySelector('span').textContent = 'Phân tích lại';
        }
      }
    } catch (err) {
      console.warn('[AI Web] Tab query error:', err);
    }
  }

  if (!hasCachedResult) {
    applyModuleSettings();
  }

  // Mở Settings
  document.getElementById('settingsBtn').addEventListener('click', () => UI.showView('settingsView'));

  // Mở Deepfake Detail: ưu tiên hiển thị báo cáo nếu vừa quét tổng hợp, hoặc mở scanner chọn media
  document.querySelectorAll('[data-df-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      if (State.isScanning) return;
      setDeepfakeDetailTab(btn.dataset.dfTab);
    });
  });

  const modeButtons = [...document.querySelectorAll('.scan-mode')];
  const updateScanMode = mode => {
    if (State.isScanning) return;
    const targetBtn = modeButtons.find(button => button.dataset.mode === mode);
    if (targetBtn?.disabled) return;
    State.scanMode = mode;
    for (const button of modeButtons) {
      const selected = button.dataset.mode === mode;
      button.classList.toggle('selected', selected);
      button.setAttribute('aria-pressed', String(selected));
    }
    document.getElementById('scanBtn').querySelector('span').textContent = getScanButtonLabel(mode);
  };
  modeButtons.forEach(button => button.addEventListener('click', () => updateScanMode(button.dataset.mode)));
  document.getElementById('scanBtn').addEventListener('click', () => {
    if (State.scanMode === 'deepfake') openDeepfakeDetail({ preferReport: false });
    else if (State.scanMode === 'phishing') runPhishingOnly();
    else runScan();
  });

  document.getElementById('deepfakeDetailBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    openDeepfakeDetail({ preferReport: true });
  });

  document.getElementById('deepfakeCard').addEventListener('click', (e) => {
    if (e.target.closest('.module-btn')) return;
    openDeepfakeDetail({ preferReport: true });
  });

  // Mở Phishing Detail (kể cả khi chưa scan, hiển thị empty state có nút scan)
  const openPhishingDetail = () => {
    if (!State.results) {
      renderPhishingDetail(null);
    } else {
      renderPhishingDetail(State.results.phishing);
    }
    UI.showView('phishingDetailView');
  };

  document.getElementById('phishingDetailBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    openPhishingDetail();
  });

  document.getElementById('phishingCard').addEventListener('click', (e) => {
    if (e.target.closest('.module-btn')) return;
    openPhishingDetail();
  });

  // Các nút Quay lại
  document.getElementById('backFromDeepfake').addEventListener('click', () => UI.showMainView());
  document.getElementById('backFromPhishing').addEventListener('click', () => UI.showMainView());
  document.getElementById('backFromSettings').addEventListener('click', () => UI.showMainView());

  // Lưu cài đặt & Slider
  document.getElementById('saveSettingsBtn').addEventListener('click', saveSettings);
  document.getElementById('riskThreshold').addEventListener('input', (e) => {
    document.getElementById('thresholdVal').textContent = e.target.value;
  });

  // Kiểm tra kết nối backend
  document.getElementById('testConnBtn').addEventListener('click', async () => {
    const endpoint = document.getElementById('apiEndpoint').value;
    const resultEl = document.getElementById('connResult');
    resultEl.textContent = 'Đang kiểm tra...';
    resultEl.className = 'conn-result';
    try {
      const health = await ApiService.checkHealth(endpoint);
      syncDeepfakeDetectorOptions(health);
      resultEl.textContent = '✓ Kết nối thành công';
      resultEl.className = 'conn-result success';
    } catch {
      resultEl.textContent = '✗ Không thể kết nối. Kiểm tra backend đang chạy.';
      resultEl.className = 'conn-result error';
    }
  });

  // Grad-CAM Lightbox Zoom Modal
  const closeHeatmapModal = () => {
    const modal = document.getElementById('heatmapModal');
    if (modal) modal.style.display = 'none';
  };
  document.getElementById('deepfakeDetailContent')?.addEventListener('click', (e) => {
    const img = e.target.closest('img.gradcam-zoomable');
    if (!img) return;
    const modal = document.getElementById('heatmapModal');
    const modalImg = document.getElementById('heatmapModalImg');
    const captionEl = document.getElementById('heatmapModalCaption');
    if (!modal || !modalImg) return;
    modalImg.src = img.src;
    if (captionEl) captionEl.textContent = img.dataset.zoomCaption || img.alt || '';
    modal.style.display = 'flex';
  });
  document.getElementById('closeHeatmapModal')?.addEventListener('click', closeHeatmapModal);
  document.getElementById('heatmapModalBackdrop')?.addEventListener('click', closeHeatmapModal);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeHeatmapModal();
  });

  if (pendingPersistentScan) {
    window.setTimeout(() => {
      if (State.mediaMode === 'video') scanSelectedVideo();
      else scanSelectedImages();
    }, 0);
  }
});

window.addEventListener('pagehide', () => {
  if (!State.isScanning) return;
  State.mediaAbortController?.abort();
  if (State.mediaSessionId) ApiService.finishMediaSession(State.mediaSessionId);
  if (State.selectedVideo && State.currentTabId && typeof chrome !== 'undefined') {
    chrome.tabs?.sendMessage?.(State.currentTabId, { action: 'restoreVideoAfterCapture', id: State.selectedVideo }).catch(() => { });
  }
});

