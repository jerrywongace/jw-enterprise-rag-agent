# 本地服务部署与故障排错手册 (Ops Runbook)

## 1. 服务日志排查
遇到 API 超时或 Webhook 投递失败时，优先检查 `logs/audit.jsonl` 中的 `trace_id` 与状态码。

## 2. 安全边界
严禁在配置文件或脚本中硬编码 API Key、Token 或手机号，所有凭证必须通过环境变量注入。
