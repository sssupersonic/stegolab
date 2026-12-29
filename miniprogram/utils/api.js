const env = require("../env");

function getRuntimeConfig() {
  if (!env.envId) {
    throw new Error("env.js missing envId. Please configure your WeChat cloud environment.");
  }
  if (!env.serviceName) {
    throw new Error("env.js missing serviceName. Please configure your cloud hosting service name.");
  }
  return env;
}

function unwrapResponse(res) {
  if (!res) {
    return {};
  }
  return Object.prototype.hasOwnProperty.call(res, "data") ? res.data : res;
}

function extractErrorMessage(resBody, fallbackMessage) {
  if (!resBody) {
    return fallbackMessage;
  }
  if (typeof resBody === "string") {
    return resBody;
  }
  return resBody.detail || resBody.error || resBody.message || fallbackMessage;
}

function joinUrl(baseUrl, path) {
  const base = String(baseUrl || "").replace(/\/+$/, "");
  const suffix = String(path || "").startsWith("/") ? path : `/${path || ""}`;
  return `${base}${suffix}`;
}

function sleep(ms) {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function createClientRequestId() {
  return `mp_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function withClientRequestId(data) {
  const payload = { ...(data || {}) };
  if (!payload.client_request_id) {
    payload.client_request_id = createClientRequestId();
  }
  return payload;
}

function isTransientCloudError(error) {
  const message = ((error && error.message) || "").toLowerCase();
  return (
    message.includes("102002") ||
    message.includes("system error") ||
    message.includes("timeout") ||
    message.includes("disconnected") ||
    message.includes("socket") ||
    message.includes("cloud.callcontainer:fail")
  );
}

function requestDirect(path, method, data) {
  const config = getRuntimeConfig();
  return new Promise((resolve, reject) => {
    wx.request({
      url: joinUrl(config.debugBaseUrl, path),
      method: method || "GET",
      header: {
        "content-type": "application/json",
      },
      data: data || {},
      success(res) {
        const body = unwrapResponse(res);
        if (res && res.statusCode && res.statusCode >= 400) {
          reject(new Error(extractErrorMessage(body, "Local debug service returned an error.")));
          return;
        }
        resolve(body);
      },
      fail(err) {
        reject(new Error(extractErrorMessage(err, "Failed to call local debug service.")));
      },
    });
  });
}

function callContainerOnce(path, method, data) {
  const config = getRuntimeConfig();
  if (config.debugBaseUrl) {
    return requestDirect(path, method, data);
  }
  return new Promise((resolve, reject) => {
    wx.cloud.callContainer({
      config: {
        env: config.envId,
      },
      path,
      method: method || "GET",
      header: {
        "X-WX-SERVICE": config.serviceName,
        "content-type": "application/json",
      },
      data: data || {},
      success(res) {
        const body = unwrapResponse(res);
        if (res && res.statusCode && res.statusCode >= 400) {
          reject(new Error(extractErrorMessage(body, "Cloud service returned an error.")));
          return;
        }
        resolve(body);
      },
      fail(err) {
        reject(new Error(extractErrorMessage(err, "Failed to call cloud container.")));
      },
    });
  });
}

async function callContainer(path, method, data, options) {
  const payload = withClientRequestId(data);
  const retryDelays = (options && options.retryDelays) || [500, 1200];
  let lastError = null;

  for (let attempt = 0; attempt <= retryDelays.length; attempt += 1) {
    try {
      return await callContainerOnce(path, method, payload);
    } catch (error) {
      lastError = error;
      if (attempt >= retryDelays.length || !isTransientCloudError(error)) {
        throw error;
      }
      await sleep(retryDelays[attempt]);
    }
  }

  throw lastError || new Error("Failed to call cloud container.");
}

function getHealth() {
  return callContainer("/api/health", "GET", {});
}

function warmupContainer() {
  return getHealth().catch(() => null);
}

function postAnalyze(payload) {
  return callContainer("/api/analyze", "POST", payload);
}

function postExtract(payload) {
  return callContainer("/api/extract", "POST", payload);
}

function postEmbed(payload) {
  return callContainer("/api/embed", "POST", payload);
}

module.exports = {
  getRuntimeConfig,
  getHealth,
  postAnalyze,
  postExtract,
  postEmbed,
  warmupContainer,
};
