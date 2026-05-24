# 線上部署方式

最快方式是使用 Streamlit Community Cloud。

## 1. 上傳到 GitHub

建立一個新的 GitHub repository，並放入這些檔案：

- `app.py`
- `requirements.txt`
- `runtime.txt`
- `.streamlit/config.toml`
- `README.md`

## 2. 建立 Streamlit App

1. 前往 https://share.streamlit.io/
2. 使用 GitHub 登入。
3. 點選 `New app`。
4. Repository 選剛剛上傳的 repo。
5. Branch 選 `main`。
6. Main file path 填 `app.py`。
7. 點選 `Deploy`。

## 3. 更新既有網站

如果你要更新原本的網站：

https://finance-app-k5cltfyt8h4mrix7g3shxc.streamlit.app/

請到 Streamlit Cloud 的該 app 管理頁面，確認它連到哪一個 GitHub repo，然後把這個資料夾的檔案推到同一個 repo。Streamlit Cloud 會自動重新部署。
