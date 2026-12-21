import html
import os
import pickle
import string

import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

st.set_page_config(page_title="SpamShield", page_icon="🛡️", layout="wide")


SPAM = """You have won a free prize. Call now to claim
URGENT! Your account is suspended. Verify your password now
Get a loan approved in 5 minutes, no documents needed
Congratulations, your number won the lucky draw
Claim your free recharge by clicking this link
Earn money from home daily, join today
Your KYC has expired. Update now or your card will be blocked
Exclusive offer: 90 percent discount only today
You are selected for a free holiday package, reply YES
Lowest price medicines online, order now
Free entry in our weekly competition, text WIN to enter
Your parcel is held. Pay the small fee using this link
Double your investment in seven days, guaranteed
Final notice: claim your cashback before midnight
Hot singles are waiting, subscribe now
Work part time and get paid per like, message us
Your reward points expire today, redeem immediately
Free ringtone for your mobile, send TONE now
You have been pre-approved for a premium credit card
Share your OTP to receive your refund
Win a brand new phone, just answer one question
Electricity will be cut tonight, call this officer now
Job offer without interview, pay registration fee
Click here to unlock your free gift voucher
Crypto signal group, profit assured, join fast
Your lottery amount is ready for transfer
Limited seats, pay now to get your certificate
Unclaimed bonus waiting in your wallet, withdraw now
Your email storage is full, login here to upgrade
Act now, free trial ends soon, enter card details""".splitlines()

HAM = """Are we meeting for class tomorrow?
Please send me the notes from today
I will be home late, start dinner without me
Can you call me after the lecture?
The assignment deadline is Friday
Happy birthday! Have a great year
Mom asked you to buy milk on the way
The bus is delayed, I will reach by ten
Did you finish the lab record?
Thanks for your help with the project
Let's study together in the library
Our viva is scheduled for Monday morning
I left my charger in your room
What time does the movie start?
Sorry, I missed your call. I was sleeping
The professor cancelled the afternoon class
Can I borrow your calculator for the exam?
Reached the hostel safely
Lunch at the canteen at one?
Please review my code when you are free
Dad will pick you up from the station
The meeting moved to room 204
Good luck for your interview today
I have pushed the changes to the repository
Do not forget to bring your ID card
How are you feeling now? Take rest
We need one more member for our team
The wifi is not working in the lab
See you at the college gate
Your book is with me, I will return it tomorrow""".splitlines()


def transform(text, ps, stop_words):
    words = nltk.word_tokenize(text.lower())
    return " ".join(ps.stem(w) for w in words if w.isalnum() and w not in stop_words)


def use_saved(tfidf, model):
    """Use the notebook's .pkl files when they are in this folder."""
    if os.path.exists("model.pkl") and os.path.exists("vectorizer.pkl"):
        with open("vectorizer.pkl", "rb") as f:
            tfidf = pickle.load(f)
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
    return tfidf, model


@st.cache_resource(show_spinner="Training on your dataset...")
def load_resources():
    for pack in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(pack, quiet=True)
    stop_words, ps = set(stopwords.words("english")), PorterStemmer()
    stats = None
    try:
        try:
            df = pd.read_csv("spam.csv", encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv("spam.csv", encoding="latin-1")
        # same cleaning as the notebook
        df = df[["v1", "v2"]].drop_duplicates(keep="first")
        texts = [transform(t, ps, stop_words) for t in df["v2"]]
        y = (df["v1"] == "spam").astype(int)
        train, test, y_train, y_test = train_test_split(
            texts, y, test_size=0.2, random_state=2)
        tfidf = TfidfVectorizer(max_features=3000)
        model = MultinomialNB().fit(tfidf.fit_transform(train), y_train)
        tfidf, model = use_saved(tfidf, model)
        pred = model.predict(tfidf.transform(test))
        stats = {"Messages": len(df), "Spam messages": int(y.sum()),
                 "Test accuracy": f"{accuracy_score(y_test, pred):.1%}",
                 "Test precision": f"{precision_score(y_test, pred):.1%}"}
    except FileNotFoundError:
        texts = [transform(t, ps, stop_words) for t in SPAM + HAM]
        tfidf = TfidfVectorizer()
        model = MultinomialNB().fit(tfidf.fit_transform(texts),
                                    [1] * len(SPAM) + [0] * len(HAM))
    tfidf, model = use_saved(tfidf, model)
    return tfidf, model, stop_words, ps, stats


tfidf, model, stop_words, ps, stats = load_resources()
demo = stats is None and not (os.path.exists("model.pkl")
                             and os.path.exists("vectorizer.pkl"))


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    # keep only letters and numbers
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    # remove stopwords and punctuation
    for i in text:
        if i not in stop_words and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    # stemming
    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


def highlight(text):
    """Mark each word by whether the model links it more with spam or normal mail."""
    vocab = tfidf.vocabulary_
    lean = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    out = []
    for word in text.split():
        stems = transform_text(word).split()
        score = sum(lean[vocab[s]] for s in stems if s in vocab)
        css = "bad" if score > 0 else "good" if score < 0 else ""
        out.append(f'<span class="{css}">{html.escape(word)}</span>')
    return " ".join(out)


st.markdown("""
<style>
.block-container {max-width:1100px; padding-top:3.5rem;}
.hero {background:linear-gradient(120deg,#0F1B2D,#1D4ED8); border-radius:14px;
  padding:44px 32px; margin-bottom:12px;}
.hero h1, .hero p {color:#fff;}
.hero h1 {font-size:clamp(2rem,5vw,3.2rem); line-height:1.15;}
.letter {background:#fff; color:#0F1B2D; border:1px solid #DCE3EC; border-radius:8px;
  padding:16px; line-height:2.1; overflow-wrap:anywhere;}
.letter .bad {background:#FDE0E0;} .letter .good {background:#DCF2E3;}
</style>
<div class="hero"><h1>SpamShield</h1>
<p>Detect spam in emails and SMS using machine learning.</p></div>
""", unsafe_allow_html=True)

if demo:
    st.info("Demo mode: spam.csv not found, so the model uses the example messages.")

st.session_state.setdefault("msg", "")
st.session_state.setdefault("history", [])


def classify(texts):
    vectors = tfidf.transform([transform_text(t) for t in texts])
    known = vectors.getnnz(axis=1) > 0
    labels = ["Unknown" if not k else "Spam" if p == 1 else "Not spam"
              for p, k in zip(model.predict(vectors), known)]
    return labels, model.predict_proba(vectors)[:, 1]


def set_message(text):
    st.session_state.msg = text


home, detect, bulk, examples, insights, safety, about = st.tabs(
    ["Home", "Detector", "Bulk check", "Examples", "Model insights", "Safety and FAQ", "About"])

with home:
    st.subheader("What you can do here")
    cards = [("Check one message", "Get a verdict, a spam score and highlighted words."),
             ("Check a whole file", "Upload a CSV and download the results."),
             ("Explore the model", "See which words it links with spam.")]
    for col, (title, body) in zip(st.columns(3), cards):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(body)
    st.subheader("How it works")
    st.markdown("1. The text is lowercased, stopwords are removed and words are stemmed.\n"
                "2. TF-IDF turns the words into numbers.\n"
                "3. Naive Bayes classifies the message.")

with detect:
    left, right = st.columns(2, gap="large")
    msg = left.text_area("Your message", key="msg", height=220)
    run = left.button("Check message", type="primary", use_container_width=True)
    left.button("Clear", on_click=set_message, args=("",), use_container_width=True)
    with right:
        if run and msg.strip():
            (label,), (score,) = classify([msg])
            if label == "Unknown":
                st.warning("The model knows none of these words.")
            else:
                show = st.error if label == "Spam" else st.success
                show(f"**{label}**")
                st.metric("Spam score", f"{score:.0%}")
                st.progress(float(score))
                st.caption("Red words lean towards spam, green towards normal messages.")
                st.markdown(f'<div class="letter">{highlight(msg)}</div>',
                            unsafe_allow_html=True)
                st.session_state.history.append(
                    {"message": msg, "result": label, "spam_score": round(float(score), 3)})
        elif run:
            st.warning("Type or paste a message first.")
        else:
            st.write("Your result will appear here.")
    if st.session_state.history:
        st.subheader("History")
        past = pd.DataFrame(st.session_state.history[::-1])
        st.dataframe(past, use_container_width=True, hide_index=True)
        st.download_button("Download history", past.to_csv(index=False), "history.csv")

with bulk:
    st.write("Upload a CSV with a `text` or `v2` column. Add `label` or `v1` "
             "(ham/spam) to measure performance.")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        try:
            df = pd.read_csv(file, encoding="utf-8")
        except UnicodeDecodeError:
            file.seek(0)
            df = pd.read_csv(file, encoding="latin-1")
        df = df.rename(columns={"v1": "label", "v2": "text"}).dropna(axis=1, how="all")
        if "text" not in df or df.empty:
            st.error("No messages found. Name the message column text or v2.")
        else:
            df["result"], df["spam_score"] = classify(df["text"].fillna("").astype(str))
            st.dataframe(df, use_container_width=True)
            st.bar_chart(df["result"].value_counts())
            if "label" in df:
                actual = df["label"].astype(str).str.strip().str.lower() == "spam"
                said = df["result"] == "Spam"
                c1, c2, c3 = st.columns(3)
                c1.metric("Accuracy", f"{(actual == said).mean():.1%}")
                c2.metric("Precision", f"{actual[said].mean():.1%}" if said.any() else "n/a")
                c3.metric("Recall", f"{said[actual].mean():.1%}" if actual.any() else "n/a")
                st.write("Confusion matrix (rows are actual, columns are predicted)")
                st.table(pd.crosstab(actual.map({True: "Spam", False: "Ham"}),
                                     said.map({True: "Spam", False: "Ham"})))
                st.caption("Scores on data used for training will look better than real use.")
            st.download_button("Download results", df.to_csv(index=False), "results.csv")

with examples:
    kind = st.radio("Show", ["Spam", "Ham"], horizontal=True)
    group = SPAM if kind == "Spam" else HAM
    choice = st.selectbox(f"{len(group)} {kind.lower()} examples", group)
    st.button("Send to Detector", on_click=set_message, args=(choice,))
    st.caption("After clicking, open the Detector tab.")
    st.dataframe(pd.DataFrame({"message": group}), use_container_width=True, hide_index=True)

with insights:
    if stats:
        st.subheader("Your dataset and model")
        for col, (name, value) in zip(st.columns(4), stats.items()):
            col.metric(name, value)
    names = tfidf.get_feature_names_out()
    lean = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    top = lean.argsort()[::-1][:15]
    st.subheader("Words that lean most towards spam")
    st.bar_chart(pd.DataFrame({"strength": lean[top]}, index=names[top]))
    st.metric("Words the model knows", len(names))

with safety:
    st.subheader("Stay safe")
    st.markdown("- Never share an OTP, PIN or password by message.\n"
                "- Do not open links you were not expecting.\n"
                "- Confirm urgent requests through the official website or number.\n"
                "- In India, report cyber fraud at cybercrime.gov.in or call 1930.")
    faqs = {"Can the result be wrong?": "Yes. Treat it as a hint, not proof.",
            "Which languages work?": "English. Other languages may give poor results.",
            "Is my message saved?": "The app keeps history only for your current session."}
    for question, answer in faqs.items():
        with st.expander(question):
            st.write(answer)

with about:
    st.subheader("About the project")
    st.write("Email and SMS spam detection, a BCA (Machine Learning and Data Science) "
             "final year project.")
    st.write("Built with Python, NLTK, scikit-learn and Streamlit.")
    st.write("Future work: more languages, link checking and regular retraining.")

st.divider()
st.caption("SpamShield. Predictions can be wrong, so check important messages yourself.")
