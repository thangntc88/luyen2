import asyncio
import json
import os
import re
import sys
import tempfile
import edge_tts
import gradio as gr
from g2p_en import G2p

# Khởi tạo mô hình âm vị CMU
g2p = G2p()

# =====================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN DỮ LIỆU (HỖ TRỢ CẢ KHI ĐÓNG GÓI .EXE)
# =====================================================================
def get_app_dir():
    """Lấy thư mục chứa file chạy (.exe hoặc .py) để lưu custom_dict.json bền vững"""
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

CUSTOM_DICT_FILE = os.path.join(get_app_dir(), "custom_dict.json")

DEFAULT_CUSTOM_DICT = {
    "the": "đờ", "a": "ơ", "an": "ân", "and": "en", "of": "ợp",
    "to": "tu", "for": "pho", "with": "uýt-thờ", "this": "đít-sờ",
    "that": "đát", "yes": "dét-sờ", "no": "nâu", "you": "diu",
    "your": "do", "we": "uy", "they": "đây", "people": "PI-pồ",
    "school": "sờ-CUN", "english": "INH-glít-sờ", "museum": "miu-ZI-ầm",
    "museums": "miu-ZI-ầm-zờ", "question": "QUÉT-chần", "would": "út",
    "could": "cút", "should": "sút"
}

VOWELS = {
    'AA': 'a', 'AE': 'e', 'AH': 'ă', 'AO': 'o', 'AW': 'ao', 'AY': 'ai',
    'EH': 'e', 'ER': 'ơ', 'EY': 'ây', 'IH': 'i', 'IY': 'i', 'OW': 'âu',
    'OY': 'oi', 'UH': 'u', 'UW': 'u'
}

ONSETS = {
    'B': 'b', 'CH': 'ch', 'D': 'đ', 'DH': 'đ', 'F': 'f', 'G': 'g',
    'HH': 'h', 'JH': 'gi', 'K': 'k', 'L': 'l', 'M': 'm', 'N': 'n',
    'NG': 'ng', 'P': 'p', 'R': 'r', 'S': 'x', 'SH': 's', 'T': 'th',
    'TH': 'th', 'V': 'v', 'W': 'u', 'Y': 'd', 'Z': 'z', 'ZH': 'gi'
}

VALID_CODAS = {'M': 'm', 'N': 'n', 'NG': 'ng', 'P': 'p', 'T': 't', 'K': 'c'}

TAIL_SOUNDS = {
    'B': 'bờ', 'CH': 'ch', 'D': 'đờ', 'DH': 'đờ', 'F': 'fờ', 'G': 'gờ',
    'JH': 'giờ', 'K': 'kờ', 'L': 'ồ', 'P': 'pờ', 'R': '', 'S': 'sờ',
    'SH': 'sờ', 'T': 'tờ', 'TH': 'thờ', 'V': 'vờ', 'Z': 'zờ', 'ZH': 'giờ'
}

TONE_MAP = {
    'a': ('á', 'à', 'ạ'), 'ă': ('ắ', 'ằ', 'ặ'), 'â': ('ấ', 'ầ', 'ậ'),
    'e': ('é', 'è', 'ẹ'), 'ê': ('ế', 'ề', 'ệ'), 'i': ('í', 'ì', 'ị'),
    'o': ('ó', 'ò', 'ọ'), 'ô': ('ố', 'ồ', 'ộ'), 'ơ': ('ớ', 'ờ', 'ợ'),
    'u': ('ú', 'ù', 'ụ'), 'ư': ('ứ', 'ừ', 'ự'), 'y': ('ý', 'ỳ', 'ỵ')
}

# =====================================================================
# 2. BỘ MÁY PHIÊN ÂM & NỐI ÂM
# =====================================================================
def is_vowel(phoneme):
    return phoneme[:2] in VOWELS

def apply_vietnamese_tone(vowel_str, coda_vn, stress):
    tone_idx = None
    if coda_vn in ['p', 't', 'c']:
        tone_idx = 0 if stress in ['1', '2'] else 2
    elif coda_vn in ['m', 'n', 'ng'] and stress == '0' and vowel_str == 'ơ':
        tone_idx = 1

    if tone_idx is None:
        return vowel_str

    for char in ['ă', 'â', 'ê', 'ô', 'ơ', 'ư', 'a', 'e', 'i', 'o', 'u', 'y']:
        if char in vowel_str:
            return vowel_str.replace(char, TONE_MAP[char][tone_idx], 1)
    return vowel_str

def split_syllables(phonemes):
    vowel_indices = [i for i, p in enumerate(phonemes) if is_vowel(p)]
    if not vowel_indices:
        return []
    syllables, start = [], 0
    for idx, v_idx in enumerate(vowel_indices):
        if idx == len(vowel_indices) - 1:
            syllables.append(phonemes[start:])
        else:
            next_v_idx = vowel_indices[idx + 1]
            end = v_idx + 1 if (next_v_idx - v_idx - 1) <= 1 else v_idx + 2
            syllables.append(phonemes[start:end])
            start = end
    return syllables

def render_syllable(syl_phonemes):
    v_pos = next(i for i, p in enumerate(syl_phonemes) if is_vowel(p))
    onset, vowel_raw, coda = syl_phonemes[:v_pos], syl_phonemes[v_pos], syl_phonemes[v_pos + 1:]

    stress = vowel_raw[-1] if vowel_raw[-1].isdigit() else '0'
    v_base = vowel_raw[:2]
    v_vn = 'ơ' if (v_base == 'AH' and stress == '0') else VOWELS.get(v_base, '')

    prefix_tails, onset_vn = [], ''
    if onset:
        if len(onset) > 1 and onset[0] == 'S':
            prefix_tails.append('sờ')
            onset = onset[1:]
        onset_vn = ''.join(ONSETS.get(c, '') for c in onset)
        if onset_vn == 'k' and v_vn not in ['i', 'e', 'ây']:
            onset_vn = 'c'
        elif onset_vn == 'g' and v_vn in ['i', 'e', 'ây']:
            onset_vn = 'gh'
        elif onset_vn == 'ng' and v_vn in ['i', 'e', 'ây']:
            onset_vn = 'ngh'

    coda_vn, suffix_tails = '', []
    if coda:
        first_coda = coda[0]
        if first_coda in VALID_CODAS and v_vn not in ['ao', 'ai', 'ây', 'âu', 'oi']:
            coda_vn = VALID_CODAS[first_coda]
            remaining_coda = coda[1:]
        else:
            remaining_coda = coda
        for c in remaining_coda:
            tail = TAIL_SOUNDS.get(c, '')
            if tail:
                suffix_tails.append(tail)

    v_vn_toned = apply_vietnamese_tone(v_vn, coda_vn, stress)
    core_word = f"{onset_vn}{v_vn_toned}{coda_vn}"
    if stress == '1':
        core_word = core_word.upper()

    return '-'.join(prefix_tails + [core_word] + suffix_tails)

def phonemes_to_vn(phonemes):
    syllables = split_syllables(phonemes)
    return '-'.join(render_syllable(s) for s in syllables) if syllables else ''

def load_custom_dict():
    d = DEFAULT_CUSTOM_DICT.copy()
    if os.path.exists(CUSTOM_DICT_FILE):
        try:
            with open(CUSTOM_DICT_FILE, 'r', encoding='utf-8') as f:
                d.update(json.load(f))
        except Exception:
            pass
    return d

def convert_text(text, enable_linking=True):
    custom_dict = load_custom_dict()
    tokens = re.findall(r"[a-zA-Z']+|[.,!?;:\n]", text)
    parsed_tokens = []

    for token in tokens:
        if re.match(r"^[a-zA-Z']+$", token):
            lower_w = token.lower()
            if lower_w in custom_dict:
                parsed_tokens.append({'type': 'custom', 'text': custom_dict[lower_w]})
            else:
                phonemes = [p for p in g2p(token) if p.strip()]
                parsed_tokens.append({'type': 'word', 'raw': token, 'phonemes': phonemes})
        else:
            parsed_tokens.append({'type': 'punct', 'text': token})

    if enable_linking:
        for i in range(len(parsed_tokens) - 1):
            curr_tok, next_tok = parsed_tokens[i], parsed_tokens[i + 1]
            if curr_tok['type'] == 'word' and next_tok['type'] == 'word':
                p1, p2 = curr_tok['phonemes'], next_tok['phonemes']
                if (len(p1) >= 2 and len(p2) >= 1 and
                        not is_vowel(p1[-1]) and p1[-1] not in ['R', 'W', 'Y'] and
                        is_vowel(p2[0])):
                    p2.insert(0, p1.pop())
                    curr_tok['linked'] = True

    output, i = [], 0
    while i < len(parsed_tokens):
        tok = parsed_tokens[i]
        if tok['type'] == 'custom':
            output.append(tok['text'])
        elif tok['type'] == 'word':
            vn_str = phonemes_to_vn(tok['phonemes']) or tok['raw']
            if tok.get('linked') and i + 1 < len(parsed_tokens):
                next_vn = phonemes_to_vn(parsed_tokens[i + 1]['phonemes'])
                output.append(f"{vn_str}-{next_vn}")
                i += 1
            else:
                output.append(vn_str)
        elif tok['type'] == 'punct':
            if output and tok['text'] != '\n':
                output[-1] += tok['text']
            else:
                output.append(tok['text'])
        i += 1

    return ' '.join(output).replace(' \n ', '\n')

# =====================================================================
# 3. XỬ LÝ AUDIO TTS & GIAO DIỆN WEB GRADIO
# =====================================================================
VOICE_OPTIONS = {
    "Nữ Anh - Mỹ (Jenny - Tự nhiên)": "en-US-JennyNeural",
    "Nam Anh - Mỹ (Guy - Trầm ấm)": "en-US-GuyNeural",
    "Nữ Anh - Anh (Sonia - Chuẩn UK)": "en-GB-SoniaNeural",
    "Nam Anh - Anh (Ryan)": "en-GB-RyanNeural"
}

async def generate_tts(text, voice_code, rate_str):
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    temp_path = temp_file.name
    temp_file.close()
    communicate = edge_tts.Communicate(text, voice_code, rate=rate_str)
    await communicate.save(temp_path)
    return temp_path

def process_web_request(english_text, voice_label, speed_pct, enable_linking):
    if not english_text or not english_text.strip():
        return "", None
    vn_phonetic = convert_text(english_text, enable_linking=enable_linking)
    voice_code = VOICE_OPTIONS.get(voice_label, "en-US-JennyNeural")
    rate_str = f"{speed_pct:+d}%"
    audio_path = asyncio.run(generate_tts(english_text, voice_code, rate_str))
    return vn_phonetic, audio_path

def save_custom_word(en_word, vn_pronunciation):
    if not en_word.strip() or not vn_pronunciation.strip():
        return "⚠️ Vui lòng nhập đầy đủ từ tiếng Anh và cách đọc tiếng Việt!", get_dict_preview()
    current = load_custom_dict()
    current[en_word.strip().lower()] = vn_pronunciation.strip()
    with open(CUSTOM_DICT_FILE, 'w', encoding='utf-8') as f:
        json.dump(current, f, ensure_ascii=False, indent=2)
    return f"✅ Đã lưu từ '{en_word.strip()}' -> '{vn_pronunciation.strip()}'!", get_dict_preview()

def get_dict_preview():
    d = load_custom_dict()
    return "\n".join([f"{k}  ➔  {v}" for k, v in sorted(d.items())])

# =====================================================================
# CẬP NHẬT HÀM CHUYỂN ĐỔI (TÁCH ÂM THOÁNG + HỖ TRỢ SONG NGỮ TỪNG DÒNG)
# =====================================================================
def convert_single_line(line_text, custom_dict, enable_linking=True):
    """Chuyển đổi 1 dòng/câu tiếng Anh sang phiên âm tiếng Việt tách rời từng tiếng"""
    tokens = re.findall(r"[a-zA-Z']+|[.,!?;:]", line_text)
    parsed_tokens = []

    for token in tokens:
        if re.match(r"^[a-zA-Z']+$", token):
            lower_w = token.lower()
            if lower_w in custom_dict:
                # Thay dấu gạch ngang trong từ điển bằng dấu cách cho dễ đọc
                parsed_tokens.append({'type': 'custom', 'text': custom_dict[lower_w].replace('-', ' ')})
            else:
                phonemes = [p for p in g2p(token) if p.strip()]
                parsed_tokens.append({'type': 'word', 'raw': token, 'phonemes': phonemes})
        else:
            parsed_tokens.append({'type': 'punct', 'text': token})

    if enable_linking:
        for i in range(len(parsed_tokens) - 1):
            curr_tok, next_tok = parsed_tokens[i], parsed_tokens[i + 1]
            if curr_tok['type'] == 'word' and next_tok['type'] == 'word':
                p1, p2 = curr_tok['phonemes'], next_tok['phonemes']
                if (len(p1) >= 2 and len(p2) >= 1 and
                        not is_vowel(p1[-1]) and p1[-1] not in ['R', 'W', 'Y'] and
                        is_vowel(p2[0])):
                    p2.insert(0, p1.pop())
                    curr_tok['linked'] = True

    output, i = [], 0
    while i < len(parsed_tokens):
        tok = parsed_tokens[i]
        if tok['type'] == 'custom':
            output.append(tok['text'])
        elif tok['type'] == 'word':
            vn_str = phonemes_to_vn(tok['phonemes']).replace('-', ' ') or tok['raw']
            if tok.get('linked') and i + 1 < len(parsed_tokens):
                next_vn = phonemes_to_vn(parsed_tokens[i + 1]['phonemes']).replace('-', ' ')
                output.append(f"{vn_str} {next_vn}")
                i += 1
            else:
                output.append(vn_str)
        elif tok['type'] == 'punct':
            if output:
                output[-1] += tok['text']
            else:
                output.append(tok['text'])
        i += 1

    # Dùng 2 dấu cách giữa các từ để phân tách rõ ràng từng từ
    return '  '.join(output)

def convert_text(text, enable_linking=True, bilingual_mode=True):
    """Chuyển đổi toàn bộ văn bản (tự động ngắt theo từng câu hoặc từng dòng)"""
    custom_dict = load_custom_dict()
    
    # Tách văn bản theo từng câu (dựa vào dấu . ! ? hoặc xuống dòng) để xếp song ngữ
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    sentences = []
    for line in raw_lines:
        # Tách các câu trong cùng 1 đoạn văn nhưng vẫn giữ nguyên dấu câu cuối
        parts = re.split(r'(?<=[.!?])\s+', line)
        sentences.extend([p.strip() for p in parts if p.strip()])

    result_blocks = []
    for sent in sentences:
        vn_line = convert_single_line(sent, custom_dict, enable_linking=enable_linking)
        if bilingual_mode:
            result_blocks.append(f"🇺🇸 {sent}\n🇻🇳 {vn_line}")
        else:
            result_blocks.append(vn_line)

    # Ngăn cách giữa các cặp câu bằng 1 dòng trống cho dễ nhìn
    return "\n\n".join(result_blocks) if bilingual_mode else "\n".join(result_blocks)

# =====================================================================
# CẬP NHẬT GIAO DIỆN WEB GRADIO (THÊM TÙY CHỌN HIỂN THỊ SONG NGỮ)
# =====================================================================
VOICE_OPTIONS = {
    "Nữ Anh - Mỹ (Jenny - Tự nhiên)": "en-US-JennyNeural",
    "Nam Anh - Mỹ (Guy - Trầm ấm)": "en-US-GuyNeural",
    "Nữ Anh - Anh (Sonia - Chuẩn UK)": "en-GB-SoniaNeural",
    "Nam Anh - Anh (Ryan)": "en-GB-RyanNeural"
}

async def generate_tts(text, voice_code, rate_str):
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    temp_path = temp_file.name
    temp_file.close()
    communicate = edge_tts.Communicate(text, voice_code, rate=rate_str)
    await communicate.save(temp_path)
    return temp_path

def process_web_request(english_text, voice_label, speed_pct, enable_linking, bilingual_mode):
    if not english_text or not english_text.strip():
        return "", None
    vn_phonetic = convert_text(
        english_text,
        enable_linking=enable_linking,
        bilingual_mode=bilingual_mode
    )
    voice_code = VOICE_OPTIONS.get(voice_label, "en-US-JennyNeural")
    rate_str = f"{speed_pct:+d}%"
    audio_path = asyncio.run(generate_tts(english_text, voice_code, rate_str))
    return vn_phonetic, audio_path

def save_custom_word(en_word, vn_pronunciation):
    if not en_word.strip() or not vn_pronunciation.strip():
        return "⚠️ Vui lòng nhập đầy đủ từ tiếng Anh và cách đọc tiếng Việt!", get_dict_preview()
    current = load_custom_dict()
    current[en_word.strip().lower()] = vn_pronunciation.strip()
    with open(CUSTOM_DICT_FILE, 'w', encoding='utf-8') as f:
        json.dump(current, f, ensure_ascii=False, indent=2)
    return f"✅ Đã lưu từ '{en_word.strip()}' -> '{vn_pronunciation.strip()}'!", get_dict_preview()

def get_dict_preview():
    d = load_custom_dict()
    return "\n".join([f"{k}  ➔  {v}" for k, v in sorted(d.items())])

with gr.Blocks(title="Phiên Âm Tiếng Anh Sang Tiếng Việt + TTS") as demo:
    gr.Markdown("## 🎙️ Ứng Dụng Chuyển Tiếng Anh Sang Cách Đọc Tiếng Việt & Luyện Nghe")

    with gr.Tab("Chuyển Đổi & Nghe Đọc"):
        with gr.Row():
            with gr.Column(scale=1):
                input_box = gr.Textbox(
                    label="Nhập văn bản tiếng Anh",
                    placeholder="Ví dụ: Now, I would like to talk about museums. Being punctual is important.",
                    lines=7
                )
                with gr.Row():
                    voice_dropdown = gr.Dropdown(
                        choices=list(VOICE_OPTIONS.keys()),
                        value="Nữ Anh - Mỹ (Jenny - Tự nhiên)",
                        label="Giọng đọc mẫu"
                    )
                    speed_slider = gr.Slider(
                        minimum=-50, maximum=30, value=0, step=5,
                        label="Tốc độ đọc (%)"
                    )
                with gr.Row():
                    bilingual_checkbox = gr.Checkbox(
                        value=True,
                        label="Hiển thị song ngữ từng câu (Anh trên - Việt dưới)"
                    )
                    linking_checkbox = gr.Checkbox(
                        value=False,
                        label="Tự động nối âm (vd: like it ➔ LAI kít)"
                    )
                submit_btn = gr.Button("🚀 Chuyển Đổi & Phát Âm Thanh", variant="primary")

            with gr.Column(scale=1):
                output_box = gr.Textbox(
                    label="Kết quả phiên âm (IN HOA là trọng âm)",
                    lines=10,
                    interactive=False
                )
                audio_player = gr.Audio(
                    label="Giọng đọc bản xứ (Có thể tải MP3)",
                    type="filepath",
                    autoplay=True
                )

        submit_btn.click(
            fn=process_web_request,
            inputs=[input_box, voice_dropdown, speed_slider, linking_checkbox, bilingual_checkbox],
            outputs=[output_box, audio_player]
        )

    with gr.Tab("Từ Điển Ngoại Lệ (Custom Dict)"):
        gr.Markdown("Thêm các từ đặc biệt để ghi đè cách đọc mặc định (tự động lưu vào file custom_dict.json cạnh file chạy):")
        with gr.Row():
            new_en = gr.Textbox(label="Từ tiếng Anh (vd: python)")
            new_vn = gr.Textbox(label="Cách đọc tiếng Việt (vd: PAI thần)")
        add_btn = gr.Button("💾 Lưu Từ Mới")
        status_msg = gr.Markdown("")
        dict_display = gr.Textbox(
            label="Danh sách từ điển hiện tại",
            value=get_dict_preview(),
            lines=10,
            interactive=False
        )

        add_btn.click(
            fn=save_custom_word,
            inputs=[new_en, new_vn],
            outputs=[status_msg, dict_display]
        )

if __name__ == "__main__":
    demo.launch(inbrowser=True, server_name="127.0.0.1")

