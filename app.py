import gradio as gr
from transformers import pipeline
import pandas as pd
import plotly.express as px

# تحميل مودل معالجة اللغات الطبيعية (NLP)
sentiment_model = pipeline("sentiment-analysis", model="finiteautomata/bertweet-base-sentiment-analysis")

def analyze_reviews(text_input):
    if not text_input.strip():
        return "الرجاء إدخال نص للتحليل", None
    
    reviews = [r.strip() for r in text_input.split('\n') if r.strip()]
    results = sentiment_model(reviews)
    
    data = []
    labels_map = {'POS': 'إيجابي 😃', 'NEG': 'سلبي 😡', 'NEU': 'محايد 😐'}
    
    for rev, res in zip(reviews, results):
        label_ar = labels_map.get(res['label'], res['label'])
        data.append({
            "النص": rev,
            "النتيجة": label_ar,
            "نسبة الثقة": f"{res['score']*100:.1f}%"
        })
    
    df = pd.DataFrame(data)
    
    counts = df['النتيجة'].value_counts().reset_index()
    counts.columns = ['النتيجة', 'العدد']
    fig = px.pie(counts, values='العدد', names='النتيجة', title="توزيع مشاعر آراء العملاء", 
                 color_discrete_sequence=['#2ecc71', '#e74c3c', '#95a5a6'])
    
    return df, fig

# بناء الواجهة التفاعلية
with gr.Blocks() as demo:
    gr.Markdown("# 📊 نظام تحليل آراء ومعالجة اللغات الطبيعية (AI Sentiment Analyzer)")
    gr.Markdown("أدخل نصوص التقييمات لملاحظة استنتاج المودل والبيانات البيانية:")
    
    with gr.Row():
        with gr.Column():
            text_in = gr.Textbox(
                lines=5, 
                placeholder="Great product, loved it!\nTerrible service, very disappointed.\nIt's fine, nothing special.",
                label="آراء العملاء (Reviews)"
            )
            btn = gr.Button("🔍 تحليل النصوص بالذكاء الاصطناعي", variant="primary")
        
        with gr.Column():
            table_out = gr.Dataframe(label="النتائج التفصيلية")
            plot_out = gr.Plot(label="الرسم البياني للتوزيع")
            
    btn.click(analyze_reviews, inputs=[text_in], outputs=[table_out, plot_out])

if __name__ == "__main__":
    demo.launch()
