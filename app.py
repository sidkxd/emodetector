import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="EmoDetector", page_icon="🎭")
st.title("🎭 EmoDetector - Text Based Emotion Detection")
st.write("Enter a sentence and I'll detect the emotion behind it.")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

pipeline = load_model()
classes = pipeline.named_steps["classifier"].classes_

text = st.text_input("Your text:", placeholder="e.g., I am so happy today!")
predict = st.button("Detect Emotion")

if predict and text.strip():
    probs = pipeline.predict_proba([text])[0]
    idx = probs.argmax()
    emotion = classes[idx]
    confidence = probs[idx]

    st.markdown(f"### Result: **{emotion}**")
    st.progress(float(confidence))
    st.caption(f"Confidence: {confidence:.1%}")

    with st.expander("All scores"):
        for cls, prob in sorted(zip(classes, probs), key=lambda x: -x[1]):
            st.write(f"{cls}: {prob:.2%}")
elif predict:
    st.warning("Please enter some text.")
