"""
Gradio demo (İklim)

Röntgen yüklenir -> tahmin (normal / zatürre), olasılıklar ve Grad-CAM ısı haritası.

Colab'da:
    from demo import build_demo
    demo = build_demo(model, device, threshold=0.5)
    demo.launch(share=True)   # paylaşılabilir link üretir (72 saat geçerli)
"""

import gradio as gr

from gradcam import GradCAM, explain_image

WARNING = (
    "⚠️ **Bu sistem tıbbi teşhis aracı değildir.** Yalnızca ders projesi amaçlıdır "
    "ve tek bir veri setiyle (Kaggle Chest X-Ray, çocuk hastalar) eğitilmiştir."
)


def build_demo(model, device, threshold=0.5, model_name="Model", examples=None):
    gc = GradCAM(model)

    def predict(img):
        if img is None:
            return None, None, ""
        r = explain_image(model, img, device, threshold, gc)
        p = r["probs"]["PNEUMONIA"]
        label = {"Normal": r["probs"]["NORMAL"], "Zatürre": p}
        verdict = "Zatürre" if r["pred"] == "PNEUMONIA" else "Normal"
        if r["pred"] == "PNEUMONIA":
            note = ("Isı haritasında kırmızı bölgeler, modelin *zatürre* kararına en çok "
                    "katkı veren alanlardır.")
        else:
            note = ("Model belirgin bir zatürre bulgusu görmedi. Isı haritası her görüntüde "
                    "kendi içinde ölçeklendiği için yine renkli görünür; buradaki kırmızı "
                    "bölgeler yalnızca görüntüdeki *en güçlü* (ama zayıf) zatürre sinyalini gösterir.")
        text = f"**Tahmin: {verdict}** (zatürre olasılığı {p:.1%}, eşik {threshold:.2f})\n\n{note}"
        return label, r["overlay"], text

    with gr.Blocks(title="Zatürre Tespiti") as demo:
        gr.Markdown(f"# Göğüs Röntgeninden Zatürre Tespiti\nModel: {model_name}")
        gr.Markdown(WARNING)
        with gr.Row():
            inp = gr.Image(type="pil", label="Röntgen yükle", image_mode="RGB")
            cam_out = gr.Image(type="pil", label="Grad-CAM ısı haritası")
        with gr.Row():
            label_out = gr.Label(num_top_classes=2, label="Olasılıklar")
            text_out = gr.Markdown()
        btn = gr.Button("Tahmin et", variant="primary")
        btn.click(predict, inputs=inp, outputs=[label_out, cam_out, text_out])
        if examples:
            gr.Examples(examples=examples, inputs=inp)
    return demo
