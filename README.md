# yyqt

腾讯云股票策略服务相关代码。

本仓库当前收录 **波浪尺选股策略 (`/blc`)** 的修复版本：

- `backend/router_blc.py` — `/api/blc` 路由（v2，仅依赖 K 线，不依赖会停更的筹码数据）
- `pages/blc.html` — `/blc` 前端页面
- `docs/波浪尺策略说明.md` — 策略逻辑、参数与回测结果说明
- `research/` — 回测/调参脚本

详见 [docs/波浪尺策略说明.md](docs/波浪尺策略说明.md)。
