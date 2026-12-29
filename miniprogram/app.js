const env = require("./env");
const { warmupContainer } = require("./utils/api");

App({
  globalData: {
    env,
    currentUpload: null,
    navItems: [
      { path: "/pages/about/index", label: "首页" },
      { path: "/pages/embed/index", label: "隐写嵌入" },
      { path: "/pages/analyze/index", label: "隐写检测" },
      { path: "/pages/extract/index", label: "隐写提取" },
    ],
  },

  onLaunch() {
    if (!wx.cloud) {
      return;
    }
    const options = {
      traceUser: true,
    };
    if (env.envId) {
      options.env = env.envId;
    }
    wx.cloud.init(options);
    warmupContainer();
  },

  setCurrentUpload(payload) {
    this.globalData.currentUpload = payload;
  },
});
