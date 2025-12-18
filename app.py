import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

st.set_page_config(
    page_title="NeuroScan - AI Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
    * {font-family: 'Poppins', sans-serif;}
    .main, .stApp {background: linear-gradient(135deg, #1e3c72 0%, #2a5298 50%, #7e22ce 100%);}
    h1 {color: white !important; text-shadow: 3px 3px 6px rgba(0,0,0,0.3); font-weight: 700 !important; font-size: 3.5em !important;}
    .subtitle {color: rgba(255,255,255,0.95); font-size: 1.3em; margin-bottom: 30px; text-shadow: 1px 1px 3px rgba(0,0,0,0.2);}
    .upload-box {background: rgba(255,255,255,0.95); border-radius: 25px; padding: 50px; box-shadow: 0 10px 40px rgba(0,0,0,0.2); text-align: center;}
    .info-box {background: rgba(255,255,255,0.95); border-radius: 20px; padding: 30px; box-shadow: 0 8px 30px rgba(0,0,0,0.2); margin: 20px 0;}
    .info-box h3 {color: #1e40af; margin-top: 0; border-bottom: 3px solid #3b82f6; padding-bottom: 10px;}
    .info-box ul {line-height: 1.8; color: #333;}
    .progress-bar-container {background: rgba(255,255,255,0.2); border-radius: 10px; height: 30px; margin: 10px 0; overflow: hidden;}
    .progress-bar {height: 100%; border-radius: 10px; display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; transition: width 1s ease;}
</style>
""", unsafe_allow_html=True)

TUMOR_INFO = {
    "Glioma": {
        "deskripsi": "Glioma adalah jenis tumor otak yang berasal dari sel glial, yang merupakan sel pendukung di otak. Glioma termasuk tumor yang paling umum dan dapat bersifat jinak atau ganas.",
        "gejala": ["Sakit kepala yang persisten dan memburuk", "Mual dan muntah", "Kejang", "Gangguan penglihatan", "Perubahan kepribadian atau perilaku", "Kesulitan berbicara atau memahami bahasa", "Kelemahan pada satu sisi tubuh"],
        "pengobatan": ["Pembedahan untuk mengangkat tumor", "Radioterapi", "Kemoterapi", "Terapi target", "Imunoterapi", "Rehabilitasi neurologis"]
    },
    "Meningioma": {
        "deskripsi": "Meningioma adalah tumor yang tumbuh dari meninges (selaput pelindung otak dan sumsum tulang belakang). Sebagian besar meningioma bersifat jinak dan tumbuh lambat.",
        "gejala": ["Sakit kepala kronis", "Gangguan penglihatan atau penglihatan ganda", "Kehilangan pendengaran atau telinga berdenging", "Kehilangan memori", "Kejang", "Kelemahan pada lengan atau kaki", "Perubahan indra penciuman"],
        "pengobatan": ["Observasi (watchful waiting) untuk tumor kecil", "Pembedahan pengangkatan tumor", "Radioterapi stereotaktik", "Terapi radiasi fraksional", "Embolisasi tumor", "Manajemen gejala dengan obat-obatan"]
    },
    "Pituitary": {
        "deskripsi": "Tumor hipofisis (pituitary) adalah pertumbuhan abnormal di kelenjar hipofisis, kelenjar kecil di dasar otak yang mengatur hormon. Sebagian besar tumor ini bersifat jinak dan disebut adenoma hipofisis.",
        "gejala": ["Sakit kepala", "Gangguan penglihatan (terutama penglihatan perifer)", "Kelelahan berlebihan", "Perubahan berat badan yang tidak dijelaskan", "Perubahan siklus menstruasi", "Disfungsi seksual", "Pertumbuhan abnormal (akromegali)", "Intoleransi terhadap suhu dingin atau panas"],
        "pengobatan": ["Terapi obat (agonis dopamin, analog somatostatin)", "Pembedahan transsphenoidal", "Radioterapi atau radiosurgery", "Terapi penggantian hormon", "Manajemen komplikasi hormonal", "Pemantauan jangka panjang"]
    },
    "No Tumor": {
        "deskripsi": "Tidak terdeteksi adanya tumor pada scan MRI. Otak dalam kondisi sehat tanpa pertumbuhan abnormal yang signifikan.",
        "gejala": [],
        "pengobatan": []
    }
}

@st.cache_resource
def load_brain_tumor_model():
    try:
        paths = ["train_tumor_classifier.keras", r"C:\Users\LENOVO\Downloads\AI_TUMOR\brain_tumor_classifier.keras"]
        for path in paths:
            if os.path.exists(path):
                return load_model(path), path
        return None, None
    except Exception as e:
        return None, str(e)

def preprocess_image(uploaded_file):
    try:
        # Buka gambar
        img = Image.open(uploaded_file)
        
        # Konversi ke RGB jika bukan
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Crop ke square dari tengah
        width, height = img.size
        min_dim = min(width, height)
        
        # Hitung koordinat crop dari tengah
        left = (width - min_dim) // 2
        top = (height - min_dim) // 2
        right = left + min_dim
        bottom = top + min_dim
        
        # Crop ke square
        img_cropped = img.crop((left, top, right, bottom))
        
        # Resize ke 224x224
        img_resized = img_cropped.resize((224, 224), Image.LANCZOS)
        
        # Convert ke array untuk model
        img_array = np.array(img_resized).astype('float32') / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array, img_resized
    except Exception as e:
        st.error(f"Error memproses gambar: {str(e)}")
        return None, None

def predict_tumor(model, img_array):
    predictions = model.predict(img_array)
    predicted_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_idx])
    return predicted_idx, confidence, predictions[0]

st.markdown("<h1 style='text-align: center;'>🧠 NeuroScan</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle' style='text-align: center;'>AI-Powered Brain Tumor Detection & Analysis System</p>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Status Model")
    model, model_path = load_brain_tumor_model()
    if model:
        st.success("✅ Model Berhasil Dimuat")
        if model_path:
            st.caption(f"📁 {os.path.basename(model_path)}")
    else:
        st.error("❌ Model Tidak Ditemukan")
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🎯 Jenis Tumor")
    st.markdown("""
    <div style='background: rgba(59,130,246,0.2); padding: 15px; border-radius: 10px; color: white;'>
    🔴 Glioma<br>
    🟢 Tidak Ada Tumor<br>
    🔵 Meningioma<br>
    🟠 Pituitary
    </div>
    """, unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Deteksi", "📚 Informasi Tumor", "🧠 Kesehatan & Pencegahan Otak"])

with tab1:
    if model is None:
        st.error("🚫 Unable to load the model.")
        st.stop()

    classes = ["Glioma", "No Tumor", "Meningioma", "Pituitary"]
    class_colors = {"Glioma": "#ef4444", "No Tumor": "#10b981", "Meningioma": "#3b82f6", "Pituitary": "#f97316"}
    class_emojis = {"Glioma": "🔴", "No Tumor": "🟢", "Meningioma": "🔵", "Pituitary": "🟠"}

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        uploaded_file = st.file_uploader("📤 Upload Gambar Scan MRI", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        img_array, processed_img = preprocess_image(uploaded_file)
        
        if img_array is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### 📸 Gambar MRI Scan")
                st.image(processed_img, use_container_width=True, caption="224x224 RGB")
        if img_array is not None:
            with st.spinner("🔍 Menganalisis scan MRI..."):
                predicted_idx, confidence, all_predictions = predict_tumor(model, img_array)
            
            predicted_class = classes[predicted_idx]
            predicted_color = class_colors[predicted_class]
            predicted_emoji = class_emojis[predicted_class]
            
            with col2:
                st.markdown("### 🎯 Hasil Prediksi")
                st.markdown(f"""<div style='background: linear-gradient(135deg, {predicted_color} 0%, {predicted_color}dd 100%); border-radius: 20px; padding: 40px; text-align: center; box-shadow: 0 10px 40px rgba(0,0,0,0.3);'>
                    <div style='font-size: 4em;'>{predicted_emoji}</div>
                    <h2 style='color: white; margin: 10px 0; font-size: 2.5em;'>{predicted_class}</h2>
                    <div style='background: rgba(255,255,255,0.2); border-radius: 15px; padding: 15px; margin-top: 20px;'>
                        <p style='color: white; font-size: 1.2em; margin: 0;'>Tingkat Kepercayaan</p>
                        <p style='color: white; font-size: 2.5em; font-weight: bold; margin: 5px 0;'>{confidence*100:.1f}%</p>
                    </div></div>""", unsafe_allow_html=True)
                
                if confidence > 0.85:
                    st.success("🎯 Kepercayaan Sangat Tinggi")
                elif confidence > 0.70:
                    st.info("✅ Kepercayaan Tinggi")
                else:
                    st.warning("⚠️ Kepercayaan Sedang")
            
            st.markdown("<br>### 📊 Distribusi Probabilitas", unsafe_allow_html=True)
            for i, (class_name, prob) in enumerate(zip(classes, all_predictions)):
                st.markdown(f"""<div style='margin: 10px 0;'><div style='display: flex; justify-content: space-between; margin-bottom: 5px;'>
                    <span style='color: white; font-weight: 600;'>{class_emojis[class_name]} {class_name} {'⭐' if i==predicted_idx else ''}</span>
                    <span style='color: white; font-weight: bold;'>{prob*100:.1f}%</span></div>
                    <div class='progress-bar-container'><div class='progress-bar' style='width: {prob*100}%; background: {class_colors[class_name]};'></div></div></div>""", unsafe_allow_html=True)
            
            # st.markdown("<br>### 📋 Informasi Detail", unsafe_allow_html=True)
            # info = TUMOR_INFO[predicted_class]
            
            # st.markdown(f"""<div class='info-box'><h3>📖 Description</h3><p style='font-size: 1.1em; line-height: 1.8;'>{info['deskripsi']}</p></div>""", unsafe_allow_html=True)
            
            # if info['gejala']:
            #     gejala_list = ''.join([f'<li>{g}</li>' for g in info['gejala']])
            #     st.markdown(f"""<div class='info-box'><h3>⚠️ Gejala Umum</h3><ul>{gejala_list}</ul></div>""", unsafe_allow_html=True)
            
            # if info['pengobatan']:
            #     pengobatan_list = ''.join([f'<li>{p}</li>' for p in info['pengobatan']])
                # st.markdown(f"""<div class='info-box'><h3>💊 Pilihan Pengobatan</h3><ul>{pengobatan_list}</ul></div>""", unsafe_allow_html=True)
            
            st.markdown("""<div style='background: rgba(239,68,68,0.2); border-left: 5px solid #ef4444; padding: 20px; border-radius: 10px; color: white; margin-top: 20px;'>
                <h4 style='margin-top: 0; color: #fca5a5;'>⚠️ Pernyataan Medis</h4>
                <p style='margin-bottom: 0;'>Alat ini hanya untuk <b>tujuan edukasi dan penelitian</b>. Selalu konsultasikan dengan tenaga medis profesional untuk diagnosis dan pengobatan yang tepat.</p></div>""", unsafe_allow_html=True)
    else:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("""<div class='upload-box'><div style='font-size: 5em; margin-bottom: 20px;'>🧠</div>
                <h2 style='color: #1e40af;'>Siap untuk Menganalisis</h2><p style='color: #666; font-size: 1.2em;'>Upload scan MRI otak untuk memulai analisis</p></div>""", unsafe_allow_html=True)

with tab2:
    st.markdown("## 📚 Jenis & Informasi Tumor Otak")
    st.markdown("<br>", unsafe_allow_html=True)
    
    for tumor_name, info in TUMOR_INFO.items():
        tumor_color = class_colors.get(tumor_name, "#3b82f6")
        tumor_emoji = class_emojis.get(tumor_name, '🔵')
        
        with st.expander(f"{tumor_emoji} {tumor_name}", expanded=False):
            # Header dengan warna
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, {tumor_color} 0%, {tumor_color}dd 100%); 
                        padding: 20px; border-radius: 15px; text-align: center; margin-bottom: 20px;'>
                <div style='font-size: 3em;'>{tumor_emoji}</div>
                <h2 style='color: white; margin: 10px 0;'>{tumor_name}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Description Card
            st.markdown(f"""
            <div style='background: white; padding: 25px; border-radius: 15px; 
                        box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px;
                        border-left: 5px solid {tumor_color};'>
                <h3 style='color: {tumor_color}; margin-top: 0;'>📖 Deskripsi</h3>
                <p style='font-size: 1.05em; line-height: 1.8; color: #333;'>{info['deskripsi']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Symptoms Card
            if info['gejala']:
                gejala_items = ''.join([f"<li style='margin: 8px 0;'>{g}</li>" for g in info['gejala']])
                st.markdown(f"""
                <div style='background: white; padding: 25px; border-radius: 15px; 
                            box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px;
                            border-left: 5px solid #f59e0b;'>
                    <h3 style='color: #f59e0b; margin-top: 0;'>⚠️ Gejala Umum</h3>
                    <ul style='font-size: 1.05em; line-height: 1.8; color: #333;'>
                        {gejala_items}
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            
            # Treatment Card
            if info['pengobatan']:
                pengobatan_items = ''.join([f"<li style='margin: 8px 0;'>{p}</li>" for p in info['pengobatan']])
                st.markdown(f"""
                <div style='background: white; padding: 25px; border-radius: 15px; 
                            box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px;
                            border-left: 5px solid #10b981;'>
                    <h3 style='color: #10b981; margin-top: 0;'>💊 Pilihan Pengobatan</h3>
                    <ul style='font-size: 1.05em; line-height: 1.8; color: #333;'>
                        {pengobatan_items}
                    </ul>
                </div>
                """, unsafe_allow_html=True)

st.markdown("""<div style='text-align: center; color: rgba(255,255,255,0.8); padding: 30px; background: rgba(0,0,0,0.1); border-radius: 15px; margin-top: 50px;'>
    <p style='font-size: 1.1em; margin: 0;'>🚀 Didukung oleh TensorFlow & Deep Learning</p>
    <p style='margin: 10px 0 0 0;'>Dibuat dengan ❤️ untuk Penelitian AI Medis</p></div>""", unsafe_allow_html=True)

# Tab 3 - Brain Health & Prevention
with tab3:
    st.markdown("## 🧠 Panduan Kesehatan & Pencegahan Otak")
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Fun Facts Section
    st.markdown("""
    <div style='background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); 
                padding: 30px; border-radius: 20px; color: white; margin-bottom: 30px;
                box-shadow: 0 8px 25px rgba(0,0,0,0.2);'>
        <h2 style='color: white; text-align: center; margin-bottom: 25px;'>💡 Fakta Menakjubkan Tentang Otak</h2>
        <div style='display: grid; gap: 15px;'>
            <div style='background: rgba(255,255,255,0.1); padding: 20px; border-radius: 15px; border-left: 4px solid #60a5fa;'>
                <p style='margin: 0; font-size: 1.1em;'>⚡ <b>Kekuatan Listrik:</b> Otak Anda menghasilkan sekitar 23 watt listrik - cukup untuk menyalakan lampu kecil!</p>
            </div>
            <div style='background: rgba(255,255,255,0.1); padding: 20px; border-radius: 15px; border-left: 4px solid #60a5fa;'>
                <p style='margin: 0; font-size: 1.1em;'>🚀 <b>Kecepatan Super:</b> Informasi di otak berjalan dengan kecepatan hingga 432 km/jam!</p>
            </div>
            <div style='background: rgba(255,255,255,0.1); padding: 20px; border-radius: 15px; border-left: 4px solid #60a5fa;'>
                <p style='margin: 0; font-size: 1.1em;'>🧩 <b>Kompleksitas:</b> Otak manusia memiliki sekitar 86 miliar neuron yang terhubung melalui triliunan sinaps.</p>
            </div>
            <div style='background: rgba(255,255,255,0.1); padding: 20px; border-radius: 15px; border-left: 4px solid #60a5fa;'>
                <p style='margin: 0; font-size: 1.1em;'>💪 <b>Konsumsi Energi:</b> Meskipun hanya 2% dari berat tubuh, otak menggunakan 20% energi tubuh Anda!</p>
            </div>
            <div style='background: rgba(255,255,255,0.1); padding: 20px; border-radius: 15px; border-left: 4px solid #60a5fa;'>
                <p style='margin: 0; font-size: 1.1em;'>🌱 <b>Neuroplastisitas:</b> Otak Anda terus berkembang dan membentuk koneksi baru sepanjang hidup Anda!</p>
            </div>
            <div style='background: rgba(255,255,255,0.1); padding: 20px; border-radius: 15px; border-left: 4px solid #60a5fa;'>
                <p style='margin: 0; font-size: 1.1em;'>💧 <b>Komposisi:</b> Otak terdiri dari 60% lemak, menjadikannya organ paling berlemak di tubuh!</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Prevention Tips Section
    st.markdown("### 🛡️ Tips Pencegahan & Gaya Hidup Sehat")
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style='background: white; padding: 25px; border-radius: 15px; 
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px;
                    border-left: 5px solid #10b981; height: 100%;'>
            <h3 style='color: #10b981; margin-top: 0;'>🥗 Nutrisi untuk Kesehatan Otak</h3>
            <ul style='line-height: 2; color: #333;'>
                <li><b>Asam lemak Omega-3</b> dari ikan, kacang walnut, dan biji rami</li>
                <li><b>Antioksidan</b> dari buah beri, dark chocolate, dan teh hijau</li>
                <li><b>Sayuran hijau</b> seperti bayam, kale, dan brokoli</li>
                <li><b>Biji-bijian utuh</b> untuk pasokan energi stabil</li>
                <li><b>Tetap terhidrasi</b> - minum 8-10 gelas air per hari</li>
                <li><b>Batasi</b> makanan olahan, gula, dan lemak jenuh</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style='background: white; padding: 25px; border-radius: 15px; 
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px;
                    border-left: 5px solid #f59e0b; height: 100%;'>
            <h3 style='color: #f59e0b; margin-top: 0;'>🏃 Aktivitas Fisik</h3>
            <ul style='line-height: 2; color: #333;'>
                <li><b>Olahraga aerobik</b> 30 menit setiap hari (jalan, jogging, berenang)</li>
                <li><b>Yoga & peregangan</b> untuk fleksibilitas dan mengurangi stress</li>
                <li><b>Latihan kekuatan</b> 2-3 kali per minggu</li>
                <li><b>Menari</b> menggabungkan latihan fisik dan mental</li>
                <li><b>Aktivitas outdoor</b> untuk udara segar dan vitamin D</li>
                <li>Hindari duduk terlalu lama - istirahat setiap jam</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style='background: white; padding: 25px; border-radius: 15px; 
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px;
                    border-left: 5px solid #8b5cf6; height: 100%;'>
            <h3 style='color: #8b5cf6; margin-top: 0;'>🧘 Kesehatan Mental</h3>
            <ul style='line-height: 2; color: #333;'>
                <li><b>Tidur berkualitas</b> 7-9 jam per malam</li>
                <li><b>Meditasi</b> 10-15 menit setiap hari</li>
                <li><b>Manajemen stress</b> melalui teknik relaksasi</li>
                <li><b>Koneksi sosial</b> - jaga hubungan baik</li>
                <li><b>Praktik mindfulness</b> sepanjang hari</li>
                <li>Batasi waktu layar sebelum tidur</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: white; padding: 25px; border-radius: 15px; 
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px;
                    border-left: 5px solid #3b82f6; height: 100%;'>
            <h3 style='color: #3b82f6; margin-top: 0;'>🧩 Latihan Kognitif</h3>
            <ul style='line-height: 2; color: #333;'>
                <li><b>Pelajari keterampilan baru</b> - bahasa, instrumen musik, kerajinan</li>
                <li><b>Puzzle & permainan</b> - sudoku, teka-teki silang, catur</li>
                <li><b>Baca secara teratur</b> - buku, artikel, topik beragam</li>
                <li><b>Aktivitas kreatif</b> - seni, musik, menulis</li>
                <li><b>Latihan memori</b> untuk menjaga ketajaman pikiran</li>
                <li>Tantang diri dengan pengalaman baru</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style='background: white; padding: 25px; border-radius: 15px; 
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px;
                    border-left: 5px solid #ef4444; height: 100%;'>
            <h3 style='color: #ef4444; margin-top: 0;'>🛡️ Perlindungan & Keamanan</h3>
            <ul style='line-height: 2; color: #333;'>
                <li><b>Gunakan helm</b> saat bersepeda atau berkendara motor</li>
                <li><b>Batasi paparan radiasi</b> dari scan yang tidak perlu</li>
                <li><b>Gunakan perangkat hands-free</b> untuk panggilan telepon</li>
                <li><b>Hindari bahan kimia berbahaya</b> dan racun</li>
                <li><b>Pemeriksaan rutin</b> dengan dokter</li>
                <li>Laporkan sakit kepala persisten atau gejala sejak dini</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style='background: white; padding: 25px; border-radius: 15px; 
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px;
                    border-left: 5px solid #06b6d4; height: 100%;'>
            <h3 style='color: #06b6d4; margin-top: 0;'>🏥 Pemantauan Medis</h3>
            <ul style='line-height: 2; color: #333;'>
                <li><b>Skrining kesehatan tahunan</b> sesuai rekomendasi</li>
                <li><b>Pantau tekanan darah</b> dan kadar kolesterol</li>
                <li><b>Catat riwayat keluarga</b> kondisi neurologis</li>
                <li><b>Pemeriksaan mata & pendengaran</b> secara teratur</li>
                <li><b>Konseling genetik</b> jika ada riwayat keluarga</li>
                <li>Jangan abaikan tanda peringatan atau gejala</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Important Reminders
    st.markdown("""
    <div style='background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); 
                padding: 25px; border-radius: 20px; color: white; margin-top: 30px;
                box-shadow: 0 8px 25px rgba(0,0,0,0.2);'>
        <h3 style='color: white; margin-top: 0; text-align: center;'>⚠️ Pengingat Penting</h3>
        <div style='display: grid; gap: 15px;'>
            <p style='margin: 0; font-size: 1.05em; line-height: 1.8;'>
                ✓ <b>Pencegahan lebih baik daripada pengobatan</b> - terapkan kebiasaan sehat sejak dini
            </p>
            <p style='margin: 0; font-size: 1.05em; line-height: 1.8;'>
                ✓ <b>Deteksi dini menyelamatkan nyawa</b> - jangan abaikan tanda peringatan
            </p>
            <p style='margin: 0; font-size: 1.05em; line-height: 1.8;'>
                ✓ <b>Konsultasikan dengan tenaga medis profesional</b> untuk gejala yang mengkhawatirkan
            </p>
            <p style='margin: 0; font-size: 1.05em; line-height: 1.8;'>
                ✓ <b>Konsistensi adalah kunci</b> - jadikan pilihan sehat sebagai kebiasaan harian
            </p>
            <p style='margin: 0; font-size: 1.05em; line-height: 1.8;'>
                ✓ <b>Otak Anda sangat berharga</b> - rawatlah di setiap usia
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)