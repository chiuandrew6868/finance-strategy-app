# 股票策略回測 Streamlit App

這個網站可以使用歷史股價、MACD、RSI 與 Google Trends 搜尋熱度做股票策略回測，並顯示收益率、買賣點、資產曲線、交易紀錄與 CSV 匯出。

## 本機執行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 線上部署

建議使用 Streamlit Community Cloud。部署時入口檔選擇 `app.py`，依賴會從 `requirements.txt` 自動安裝。

詳細步驟請看 `DEPLOY.md`。
