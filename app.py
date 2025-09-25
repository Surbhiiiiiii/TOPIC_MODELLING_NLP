# app.py
import os
import requests
import json
import nltk
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gensim
from gensim import corpora
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import gradio as gr

# ✅ Download necessary NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# ✅ Load API key from environment variable
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# 🔹 Function to generate AI response using OpenRouter
def generate_ai_response(prompt):
    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        data=json.dumps({
            "model": "mistralai/mixtral-8x7b-instruct",
            "messages": [{"role": "user", "content": prompt}]
        })
    )
    try:
        return response.json()["choices"][0]["message"]["content"]
    except KeyError:
        return "Error: Failed to retrieve AI response."

# 🔹 Preprocess function
def preprocess(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    tokens = word_tokenize(text.lower())
    tokens = [word for word in tokens if word.isalnum() and word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return tokens

# 🔹 Sentiment analysis plot + summary
def analyze_trends(df):
    sentiment_counts = df['Sentiment'].value_counts().sort_index()
    total_reviews = sentiment_counts.sum()
    negative = sentiment_counts.get(0, 0)
    positive = sentiment_counts.get(1, 0)
    negative_pct = (negative / total_reviews) * 100 if total_reviews > 0 else 0
    positive_pct = (positive / total_reviews) * 100 if total_reviews > 0 else 0

    summary = (
        f"Total Reviews: {total_reviews}\n"
        f"Positive Reviews: {positive} ({positive_pct:.2f}%)\n"
        f"Negative Reviews: {negative} ({negative_pct:.2f}%)"
    )

    sns.set_style("whitegrid")
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(x=df['Sentiment'], palette=['red', 'green'])
    ax.set_xticklabels(["Negative Reviews", "Positive Reviews"])
    plt.title("Review Sentiment Distribution")
    plt.savefig("sentiment_analysis.png")
    plt.close()

    return summary, "sentiment_analysis.png"

# 🔹 Main processing function
def process_input(file, text, custom_prompt):
    df = None

    if file is not None:
        file_path = file
        file_extension = os.path.splitext(file_path)[1].lower()

        if file_extension == ".csv":
            df = pd.read_csv(file_path, encoding="utf-8", nrows=5000, on_bad_lines="skip")
        elif file_extension == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            data = [line.strip().split("\t") for line in lines if "\t" in line]
            df = pd.DataFrame(data, columns=["Review", "Sentiment"])
            df["Sentiment"] = df["Sentiment"].astype(int)
        else:
            return "Unsupported file format. Please upload a CSV or TXT file.", "", None

    elif text:
        df = pd.DataFrame([[text, 0]], columns=["Review", "Sentiment"])
    else:
        return "Please provide either a file or a text review.", "", None

    # Preprocess reviews
    df["Processed_Review"] = df["Review"].astype(str).apply(preprocess)

    # Filter only negative reviews
    df_negative = df[df["Sentiment"] == 0]

    if df_negative.empty:
        return "No negative reviews found.", "Sentiment trend analysis completed.", "sentiment_analysis.png"

    # Topic modeling on negative reviews
    dictionary = corpora.Dictionary(df_negative["Processed_Review"])
    corpus = [dictionary.doc2bow(review) for review in df_negative["Processed_Review"]]
    num_topics = 5
    lda_model = gensim.models.LdaModel(corpus, num_topics=num_topics, id2word=dictionary, passes=10)
    topic_descriptions = {
        i: ", ".join([word for word, _ in topic])
        for i, topic in lda_model.show_topics(num_topics=num_topics, num_words=5, formatted=False)
    }

    sentiment_analysis, plot_path = analyze_trends(df)

    # AI suggestions for each topic
    results = []
    for topic_id, topic_text in topic_descriptions.items():
        prompt = f"Topic: {topic_text}\n{custom_prompt}"
        ai_suggestion = generate_ai_response(prompt)
        results.append(f"Topic {topic_id}: {topic_text}\nAI Suggestion: {ai_suggestion}\n")

    output_text = "\n".join(results)
    return output_text, sentiment_analysis, plot_path

# 🔹 Gradio UI
with gr.Blocks(css="""
body {
    background: linear-gradient(135deg, #f7a1d7, #f0c7fa);
    font-family: 'Comic Sans MS', cursive, sans-serif;
    background-attachment: fixed;
    background-size: cover;
}
h2 {
    color: #7d5ba6;
    font-weight: bold;
    text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
}
.gr-button-primary {
    background: linear-gradient(135deg, #ffb6b9, #fae3d9);
    color: #333;
    border: none;
    font-weight: bold;
    border-radius: 8px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
}
.gr-button-primary:hover {
    background: linear-gradient(135deg, #fae3d9, #ffb6b9);
    box-shadow: 0 4px 8px rgba(0,0,0,0.2);
}
.container {
    padding: 25px;
    border-radius: 15px;
    background: rgba(255, 255, 255, 0.9);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.1);
}
label {
    font-weight: bold;
    color: #5d3a9b;
}
textarea, input {
    border-radius: 10px !important;
    border: 1px solid #e0c3fc !important;
    padding: 10px !important;
    background: #fff5f9 !important;
    transition: background-color 0.3s ease;
}
textarea:focus, input:focus {
    background: #f4d0e1 !important;
    border-color: #d3a0d0 !important;
}
""") as demo:
    with gr.Row():
        gr.Markdown("<h2 style='text-align:center;'>✨ Customer Review Analysis ✨</h2>")
    with gr.Row():
        with gr.Column(elem_classes="container"):
            file_input = gr.File(label="📂 Upload a CSV/TXT file with 'Review' and 'Sentiment'", type="filepath")
            text_input = gr.Textbox(label="💬 Or manually enter a review:", placeholder="E.g., The product quality was disappointing...", lines=3)
            prompt_input = gr.Textbox(
                label="🔮 Enter a custom prompt for the AI:",
                placeholder="E.g., What are the top problems customers are facing?",
                lines=3
            )
            submit_button = gr.Button("🎀 Generate Suggestions", variant="primary")

        with gr.Column(elem_classes="container"):
            output = gr.Textbox(label="🌸 AI Suggestions (Based on Topics)", interactive=False, lines=10)
            sentiment_output = gr.Textbox(label="📊 Sentiment Analysis Summary", interactive=False)
            trend_plot = gr.Image(label="📈 Sentiment Distribution Plot")

    submit_button.click(process_input, inputs=[file_input, text_input, prompt_input], outputs=[output, sentiment_output, trend_plot])

demo.launch()
