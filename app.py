import streamlit as st
from preprocess import preprocess, is_valid_input
from sentiment import get_default_classifier
from db import init_db, insert_sentiment, get_recent, get_conn

def main():
    st.set_page_config(page_title="Vietnamese Sentiment", layout="centered")
    st.title("Vietnamese Sentiment Classifier")

    st.markdown("Enter a Vietnamese sentence (can be missing diacritics). Limit: ~50 chars.")

    text = st.text_area("Input sentence", height=50)
    classify_btn = st.button("Phân loại cảm xúc")

    conn = init_db()

    # Load classifier once and show debug info to help diagnose mapping/score issues
    clf = get_default_classifier()
    with st.expander("Model info (debug)"):
        st.write({
            "model_name": getattr(clf, "model_name", None),
            "id2label": getattr(clf, "id2label", None),
        })

    if classify_btn:
        if not is_valid_input(text):
            st.error("Câu không hợp lệ: vui lòng nhập ít nhất 5 ký tự.")
        else:
            with st.spinner("Đang phân loại..."):
                p = preprocess(text, use_tokenize=False)
                try:
                    res = clf.classify(p)
                except Exception as e:
                    st.error(f"Lỗi khi gọi model: {e}")
                    return
                sentiment = res.get("label", "NEUTRAL")
                insert_sentiment(text, sentiment, conn)
                st.success(f"Kết quả: {sentiment}")
                st.write(res)

    st.header("Lịch sử phân loại (mới nhất)")
    rows = get_recent(50, conn)
    if rows:
        for idx, r in enumerate(rows, 1):
            st.write(f"{idx}. [{r[3]}] {r[2]} — {r[1]}")
    else:
        st.write("Chưa có bản ghi nào.")


if __name__ == "__main__":
    main()
