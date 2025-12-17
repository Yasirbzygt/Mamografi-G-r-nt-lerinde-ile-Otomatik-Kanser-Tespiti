from platform import python_implementation

import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
import cv2
import threading
from detector import ImageDetector

# ---- macOS için güvenli ayarlar ----
ctk.set_appearance_mode("Light")   # Dark kapalı (macOS bug önleme)
ctk.set_default_color_theme("blue")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Meme Kanseri AI Analizi")
        self.geometry("1000x650")
        self.minsize(900, 600)

        self.detector = None

        self.build_ui()

        # Modeli arayüz açıldıktan sonra yükle
        self.after(200, self.load_model_async)

    # ---------- UI ----------
    def build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---- Sol Panel ----
        self.sidebar = ctk.CTkFrame(self, width=260)
        self.sidebar.grid(row=0, column=0, sticky="ns")
        self.sidebar.grid_propagate(False)

        ctk.CTkLabel(
            self.sidebar,
            text="AI Teşhis",
            font=ctk.CTkFont(size=26, weight="bold")
        ).pack(pady=(30, 20))

        self.btn_upload = ctk.CTkButton(
            self.sidebar,
            text="Model Yükleniyor...",
            state="disabled",
            height=42,
            command=self.select_image
        )
        self.btn_upload.pack(pady=15, padx=20, fill="x")

        self.lbl_result = ctk.CTkLabel(
            self.sidebar,
            text="-",
            wraplength=220,
            font=ctk.CTkFont(size=18, weight="bold")
        )
        self.lbl_result.pack(pady=(25, 5))

        self.lbl_conf = ctk.CTkLabel(
            self.sidebar,
            text="",
            font=ctk.CTkFont(size=14)
        )
        self.lbl_conf.pack()

        ctk.CTkButton(
            self.sidebar,
            text="Çıkış",
            command=self.destroy,
            fg_color="#dddddd",
            text_color="black"
        ).pack(side="bottom", pady=30, padx=20, fill="x")

        # ---- Sağ Panel ----
        self.image_area = ctk.CTkLabel(
            self,
            text="Model yükleniyor...",
            fg_color="#f2f2f2",
            corner_radius=12,
            font=ctk.CTkFont(size=16)
        )
        self.image_area.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

    # ---------- MODEL ----------
    def load_model_async(self):
        threading.Thread(target=self.load_model, daemon=True).start()

    def load_model(self):
        try:
            self.detector = ImageDetector(model_name="best.pt")
            self.after(0, self.model_ready)
        except Exception as e:
            self.after(0, lambda: self.image_area.configure(text=str(e)))

    def model_ready(self):
        self.btn_upload.configure(text="Görüntü Seç", state="normal")
        self.image_area.configure(text="Analiz için bir görüntü seçin")

    # ---------- IMAGE ----------
    def select_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Görseller", "*.png *.jpg *.jpeg *.bmp")]
        )
        if not path:
            return

        threading.Thread(target=self.process_image, args=(path,), daemon=True).start()

    def process_image(self, path):
        img, diagnosis, conf, color = self.detector.predict_image(path)

        if img is None:
            self.after(0, lambda: self.lbl_result.configure(text="Hata!", text_color="red"))
            return

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img)
        pil.thumbnail((750, 550))

        tk_img = ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)

        hex_color = "#17363b"

        self.after(0, lambda: self.update_ui(tk_img, diagnosis, conf, hex_color))

    def update_ui(self, image, diagnosis, conf, color):
        self.image_area.configure(image=image, text="")
        self.lbl_result.configure(text=diagnosis, text_color=color)
        self.lbl_conf.configure(text=f"Güven Skoru: %{conf * 100:.1f}")


if __name__ == "__main__":
    app = App()
    app.mainloop()
