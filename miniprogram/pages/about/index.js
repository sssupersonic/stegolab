Page({
  goPage(event) {
    const path = event.currentTarget.dataset.path;
    if (!path || path === `/${this.route}`) {
      return;
    }
    wx.redirectTo({ url: path });
  },
});
