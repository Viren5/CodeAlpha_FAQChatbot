import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fuzzywuzzy import fuzz


st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="wide"
)


# ---------------- DATA ----------------

faq_data = pd.read_csv("faq_data.csv")

questions = faq_data["question"].astype(str).tolist()


vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1,3),
    stop_words="english",
    max_features=5000
)


question_vectors = vectorizer.fit_transform(questions)



# ---------------- MEMORY ----------------

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role":"assistant",
            "content":
            "Hello 👋 I am your AI FAQ Assistant. Ask me anything!"
        }
    ]



# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("💬 Chat History")


    if st.button("🗑️ Clear All"):

        st.session_state.messages = [
            {
                "role":"assistant",
                "content":
                "Hello 👋 I am your AI FAQ Assistant."
            }
        ]

        st.rerun()


    st.divider()



    i = 0

    while i < len(st.session_state.messages):


        # first welcome message
        if i == 0:

            st.write(
                "🤖 " +
                st.session_state.messages[i]["content"]
            )

            i += 1
            continue



        if st.session_state.messages[i]["role"] == "user":


            st.write(
                "👤 " +
                st.session_state.messages[i]["content"]
            )


            if i+1 < len(st.session_state.messages):

                st.write(
                    "🤖 " +
                    st.session_state.messages[i+1]["content"]
                )


            if st.button(
                "❌ Delete",
                key=f"delete_{i}"
            ):


                # delete question
                st.session_state.messages.pop(i)


                # delete answer also
                if (
                    i < len(st.session_state.messages)
                    and
                    st.session_state.messages[i]["role"]=="assistant"
                ):

                    st.session_state.messages.pop(i)


                st.rerun()


            st.divider()

            i += 2


        else:

            i += 1




    with st.expander("📚 FAQs"):

        st.dataframe(
            faq_data,
            hide_index=True
        )




# ---------------- MAIN CHAT ----------------


st.title("🤖 AI FAQ Chatbot")

st.caption(
    "Ask questions about AI, ML, Python and more"
)



# display main chat

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )




user_question = st.chat_input(
    "Type your question..."
)



if user_question:


    st.session_state.messages.append(
        {
            "role":"user",
            "content":user_question
        }
    )


    with st.chat_message("user"):

        st.write(user_question)



    # ---------- MATCHING ----------


    user_vector = vectorizer.transform(
        [user_question]
    )


    similarity = cosine_similarity(
        user_vector,
        question_vectors
    )


    best_match_index = similarity.argmax()

    confidence = similarity[0][best_match_index]



    # fuzzy

    for i, question in enumerate(questions):

        score = fuzz.partial_ratio(
            user_question.lower(),
            question.lower()
        )


        if score > 85:

            best_match_index=i
            confidence=1
            break




    if confidence >= 0.60:

        answer = faq_data.iloc[
            best_match_index
        ]["answer"]


    else:

        answer = (
            "Sorry, I don't know the answer "
            "to that question."
        )



    with st.chat_message("assistant"):

        st.write(answer)



    st.session_state.messages.append(
        {
            "role":"assistant",
            "content":answer
        }
    )