import os
import json
import time
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk
import face_recognition
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.backends import default_backend

# ---------------- Config / thresholds ----------------------------------------
CLAVE_FILE = "clave_aes.enc"
META_FILE = "metadata_encriptada.bin"
SCALE = 0.45  # scale for processing (smaller = faster)
FRAME_SKIP = 4  # heavy processing every FRAME_SKIP frames
LIVENESS_EVERY = 10  # run liveness PRO every N frames
EYE_AR_THRESH = 0.22  # EAR threshold for blink
FRAMES_CLOSED_REQ = 2  # consecutive frames to count a blink
LIVENESS_SCORE_THRESHOLD = 2.6  # threshold to consider "live"
LIVENESS_DECAY = 0.92  # decay multiplier per check (avoid quick spikes)
# ------------------------------------------------------------------------------

# ---------------- Crypto helpers --------------------------------------------
def generar_clave_aes():
    return os.urandom(32)

def derivar_clave(password, salt):
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=390000,  # Sin cambios en la clave maestra
        backend=default_backend()
    )
    return kdf.derive(password.encode())

def cifrar_datos(datos: bytes, clave: bytes):
    nonce = os.urandom(12)
    cipher = Cipher(algorithms.AES(clave), modes.GCM(nonce))
    encryptor = cipher.encryptor()
    cifrado = encryptor.update(datos) + encryptor.finalize()
    return nonce, encryptor.tag, cifrado

def descifrar_datos(nonce, cifrado, tag, clave):
    cipher = Cipher(algorithms.AES(clave), modes.GCM(nonce, tag))
    decryptor = cipher.decryptor()
    return decryptor.update(cifrado) + decryptor.finalize()
# ------------------------------------------------------------------------------

# ---------------- Tkinter modal password helper -----------------------------
def simple_password_dialog(title, prompt, show="*"):
    d = tk.Toplevel(root)
    d.title(title)
    d.resizable(False, False)
    tk.Label(d, text=prompt, padx=8, pady=6).pack()
    ent = tk.Entry(d, show=show, width=32)
    ent.pack(padx=8, pady=4)
    result = {"value": None}
    def on_ok():
        result["value"] = ent.get()
        d.destroy()
    def on_cancel():
        d.destroy()
    btn_frame = tk.Frame(d)
    btn_frame.pack(pady=8)
    tk.Button(btn_frame, text="OK", width=10, command=on_ok).pack(side="left", padx=6)
    tk.Button(btn_frame, text="Cancelar", width=10, command=on_cancel).pack(side="left", padx=6)
    d.transient(root)
    d.grab_set()
    root.wait_window(d)
    return result["value"]
# ------------------------------------------------------------------------------

# ---------------- Master key persistence (AES key protected by password) ------
def cargar_o_crear_clave():
    # returns raw AES key (32 bytes)
    if not os.path.exists(CLAVE_FILE):
        password = simple_password_dialog("Configurar", "Cree una contraseña maestra:")
        if password is None:
            raise SystemExit("Se requiere contraseña maestra.")
        confirm = simple_password_dialog("Confirmar", "Repita la contraseña maestra:")
        if not password or password != confirm:
            messagebox.showerror("Error", "Contraseñas inválidas. Intente de nuevo.")
            return cargar_o_crear_clave()
        clave_aes = generar_clave_aes()
        salt = os.urandom(16)
        clave_derivada = derivar_clave(password, salt)
        nonce, tag, cifrado = cifrar_datos(clave_aes, clave_derivada)
        with open(CLAVE_FILE, "wb") as f:
            f.write(salt + nonce + tag + cifrado)
        messagebox.showinfo("Clave creada", "Contraseña maestra creada y protegida. Guarda la contraseña en un lugar seguro.")
        return clave_aes
    # load
    password = simple_password_dialog("Autenticación", "Ingrese la contraseña maestra:")
    if password is None:
        raise SystemExit("Se requiere contraseña.")
    with open(CLAVE_FILE, "rb") as f:
        raw = f.read()
        salt, nonce, tag, cifrado = raw[:16], raw[16:28], raw[28:44], raw[44:]
    try:
        clave_derivada = derivar_clave(password, salt)
        clave_aes = descifrar_datos(nonce, cifrado, tag, clave_derivada)
        return clave_aes
    except Exception:
        messagebox.showerror("Error", "Contraseña incorrecta o datos dañados.")
        return cargar_o_crear_clave()
# ------------------------------------------------------------------------------

# ---------------- Metadata persistence (encrypted) --------------------------
def guardar_metadata_atomic(metadata_dict, clave):
    datos = json.dumps(metadata_dict).encode()
    nonce, tag, cifrado = cifrar_datos(datos, clave)
    tmp = META_FILE + ".tmp"
    with open(tmp, "wb") as f:
        f.write(nonce + tag + cifrado)
    os.replace(tmp, META_FILE)

def cargar_metadata(clave):
    if not os.path.exists(META_FILE):
        return {"usuarios": []}
    with open(META_FILE, "rb") as f:
        raw = f.read()
    try:
        nonce, tag, cifrado = raw[:12], raw[12:28], raw[28:]
        datos = descifrar_datos(nonce, cifrado, tag, clave)
        return json.loads(datos.decode())
    except Exception:
        messagebox.showwarning("Advertencia", "No se pudo descifrar metadata (clave incorrecta o archivo corrupto). Inicializando vacío.")
        return {"usuarios": []}
# ------------------------------------------------------------------------------

# -------------------- OpenCV Anti-Spoofing (Motion + Texture + Depth) --------------------
prev_gray_for_flow = None
motion_score = 0.0
texture_score = 0.0
depth_score = 0.0

def analyze_motion(frame_gray, face_box):
    global prev_gray_for_flow
    global motion_score
    top, right, bottom, left = face_box
    roi = frame_gray[top:bottom, left:right]
    if prev_gray_for_flow is None:
        prev_gray_for_flow = frame_gray
        return 0.0
    flow = cv2.calcOpticalFlowFarneback(prev_gray_for_flow, frame_gray,
                                        None, 0.5, 3, 15, 3, 5, 1.2, 0)
    # extraer flujo SOLO dentro de la cara (evita falsos positivos)
    flow_roi = flow[top:bottom, left:right]
    mag, ang = cv2.cartToPolar(flow_roi[..., 0], flow_roi[..., 1])
    mean_motion = np.mean(mag)
    # Si hay cero movimiento es sospechoso (foto estática)
    if mean_motion < 0.15:
        motion_score -= 0.5
    else:
        motion_score += 0.8
    prev_gray_for_flow = frame_gray
    return motion_score

def analyze_texture(frame_gray, face_box):
    global texture_score
    top, right, bottom, left = face_box
    roi = frame_gray[top:bottom, left:right]
    # Variación de textura (LBP simple)
    lap = cv2.Laplacian(roi, cv2.CV_64F)
    var_lap = lap.var()
    # Las pantallas y fotos tienen MUY baja varianza
    if var_lap < 25:
        texture_score -= 1.0
    else:
        texture_score += 0.6
    return texture_score

def analyze_depth(frame_gray, face_box):
    global depth_score
    top, right, bottom, left = face_box
    roi = frame_gray[top:bottom, left:right]
    # Gradientes: rostros reales → bordes suaves, fotos/pantallas → bordes duros
    sobelx = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=5)
    edge_strength = np.mean(np.abs(sobelx)) + np.mean(np.abs(sobely))
    # pantallas tienen bordes muy marcados
    if edge_strength > 190:
        depth_score -= 1.0
    else:
        depth_score += 0.7
    return depth_score
# ---------------- Liveness PRO (optimized, low resource) ---------------------
liveness_score = 0.0
liveness_parpadeo = 0.0
liveness_micromov = 0.0
liveness_cabeza = 0.0
last_landmarks = None
last_center = None
frames_closed = 0

def eye_aspect_ratio_np(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C) if C != 0 else 0.0

def liveness_pro_update(landmarks, face_box, frame_gray):
    """
    Update liveness sub-scores and return combined boolean (is_live).
    This function is lightweight and intended to be called occasionally (every N frames).
    """
    global liveness_score, liveness_parpadeo, liveness_micromov, liveness_cabeza
    global last_landmarks, last_center, frames_closed
    # decay previous small amount to avoid stale positives
    liveness_parpadeo *= LIVENESS_DECAY
    liveness_micromov *= LIVENESS_DECAY
    liveness_cabeza *= LIVENESS_DECAY
    liveness_score *= LIVENESS_DECAY
    # ----------- PARPADEO -----------
    if "left_eye" in landmarks and "right_eye" in landmarks:
        left_eye = np.array(landmarks["left_eye"])
        right_eye = np.array(landmarks["right_eye"])
        ear = (eye_aspect_ratio_np(left_eye) + eye_aspect_ratio_np(right_eye)) / 2.0
        if ear < EYE_AR_THRESH:
            frames_closed += 1
        else:
            if frames_closed >= FRAMES_CLOSED_REQ:
                liveness_parpadeo += 1.4  # blink detected
            frames_closed = 0
    # ----------- MICROMOVIMIENTOS -----------
    if last_landmarks is not None:
        mv = []
        for key in ("nose_bridge", "chin"):
            if key in landmarks and key in last_landmarks:
                a = np.array(landmarks[key][0])
                b = np.array(last_landmarks[key][0])
                mv.append(np.linalg.norm(a - b))
        if mv:
            mean_mv = float(np.mean(mv))
            if 0.4 < mean_mv < 5.0:
                liveness_micromov += 0.9
    last_landmarks = landmarks
    # ----------- MOVIMIENTO DE CABEZA -----------
    top, right, bottom, left = face_box
    cx = (left + right) // 2
    if last_center is None:
        last_center = cx
    else:
        diff = abs(cx - last_center)
        if 3 < diff < 40:
            liveness_cabeza += 0.8
        last_center = cx
    # ----------- ANTI-SPOOFING (Motion + Texture + Depth) -----------
    motion_s = analyze_motion(frame_gray, face_box)
    texture_s = analyze_texture(frame_gray, face_box)
    depth_s = analyze_depth(frame_gray, face_box)
    total_spoof_protection = (
        motion_s * 0.4
        + texture_s * 0.35
        + depth_s * 0.25
    )
    # penalizar si se detecta sospechoso
    if total_spoof_protection < 0:
        liveness_score -= 1.0
    # ----------- SUMA FINAL -----------
    liveness_score = (
        liveness_parpadeo
        + liveness_micromov
        + liveness_cabeza
    )
    is_live = liveness_score >= LIVENESS_SCORE_THRESHOLD
    return (
        is_live,
        liveness_parpadeo,
        liveness_micromov,
        liveness_cabeza,
        liveness_score,
        motion_s,
        texture_s,
        depth_s,
        total_spoof_protection
    )
# ------------------------------------------------------------------------------

# ---------------- GUI build (modern improved layout) ------------------------
root = tk.Tk()
root.title("Sistema Facial — Pro")
root.geometry("980x680")
root.configure(bg="#f4f6f8")  # soft background
# Top frame: title and status
topf = tk.Frame(root, bg="#f4f6f8")
topf.pack(side="top", fill="x", padx=12, pady=(8,0))
tk.Label(topf, text="Sistema Biométrico Seguro", font=("Inter",18,"bold"), bg="#f4f6f8").pack(side="left")
status_lbl = tk.Label(topf, text="Estado: inicializando...", font=("Inter",10), bg="#f4f6f8")
status_lbl.pack(side="right")
# Main frame: left controls, right video
main = tk.Frame(root, bg="#f4f6f8")
main.pack(fill="both", expand=True, padx=12, pady=8)
# Left panel: form + buttons + progressbars
left = tk.Frame(main, bg="#ffffff", bd=1, relief="flat")
left.pack(side="left", fill="y", padx=(0,12), pady=6)
padx = 12; pady = 8
tk.Label(left, text="Registro rápido", font=("Inter",12,"bold"), bg="#ffffff").pack(padx=padx, pady=(12,4))
frm = tk.Frame(left, bg="#ffffff")
frm.pack(padx=padx, pady=(0,10))

tk.Label(frm, text="Nombre:", anchor="w", bg="#ffffff").grid(row=0, column=0, sticky="w")
entry_nombre = tk.Entry(frm, width=28)
entry_nombre.grid(row=0, column=1, pady=4, padx=(6,0))
tk.Label(frm, text="Identificación:", anchor="w", bg="#ffffff").grid(row=1, column=0, sticky="w")
entry_id = tk.Entry(frm, width=28)
entry_id.grid(row=1, column=1, pady=4, padx=(6,0))
tk.Label(frm, text="Ciudad:", anchor="w", bg="#ffffff").grid(row=2, column=0, sticky="w")
entry_ciudad = tk.Entry(frm, width=28)
entry_ciudad.grid(row=2, column=1, pady=4, padx=(6,0))
tk.Label(frm, text="Edad:", anchor="w", bg="#ffffff").grid(row=3, column=0, sticky="w")
entry_edad = tk.Entry(frm, width=28)
entry_edad.grid(row=3, column=1, pady=4, padx=(6,0))
btn_registrar = tk.Button(left, text="Registrar nuevo rostro", width=28, bg="#0b79d0", fg="white")
btn_registrar.pack(padx=padx, pady=(6,6))
btn_admin = tk.Button(left, text="Administrar registros (Admin)", width=28)
btn_admin.pack(padx=padx, pady=(0,6))
btn_terminar = tk.Button(left, text="Terminar registro", width=28, bg="#d9534f", fg="white")
btn_terminar.pack(padx=padx, pady=(0,12))
# Liveness bars
tk.Label(left, text="Liveness — Estado (cuanto más alto mejor):", font=("Inter",10,"bold"), bg="#ffffff").pack(anchor="w", padx=padx, pady=(6,4))
bar_frame = tk.Frame(left, bg="#ffffff")
bar_frame.pack(padx=padx, pady=(0,12))
tk.Label(bar_frame, text="Parpadeo", bg="#ffffff", anchor="w").grid(row=0,column=0, sticky="w")
bar_parp = ttk.Progressbar(bar_frame, orient="horizontal", length=200, mode="determinate", maximum=5)
bar_parp.grid(row=0,column=1, padx=8, pady=2)
tk.Label(bar_frame, text="MicroMov", bg="#ffffff", anchor="w").grid(row=1,column=0, sticky="w")
bar_micro = ttk.Progressbar(bar_frame, orient="horizontal", length=200, mode="determinate", maximum=5)
bar_micro.grid(row=1,column=1, padx=8, pady=2)
tk.Label(bar_frame, text="Cabeza", bg="#ffffff", anchor="w").grid(row=2,column=0, sticky="w")
bar_head = ttk.Progressbar(bar_frame, orient="horizontal", length=200, mode="determinate", maximum=5)
bar_head.grid(row=2,column=1, padx=8, pady=2)
tk.Label(bar_frame, text="Global", bg="#ffffff", anchor="w").grid(row=3,column=0, sticky="w")
bar_global = ttk.Progressbar(bar_frame, orient="horizontal", length=200, mode="determinate", maximum=8)
bar_global.grid(row=3,column=1, padx=8, pady=6)
# Right panel: video
right = tk.Frame(main, bg="#e9eef2", bd=1)
right.pack(side="left", fill="both", expand=True, pady=6)
video_frame = tk.Frame(right, bg="#000000")
video_frame.pack(padx=8, pady=8, expand=True)
lbl_video = tk.Label(video_frame)
lbl_video.pack()
# bottom instruction
tk.Label(root, text="Consejo: para liveness, parpadea y mueve ligeramente la cabeza. (Se valida cada pocos frames).",
         font=("Inter",9), bg="#f4f6f8").pack(side="bottom", pady=(6,12))
# ---------------- Camera init ------------------------------------------------
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    messagebox.showerror("Error", "No se pudo abrir la cámara. Cierra otras apps que la usen e intenta de nuevo.")
    raise SystemExit("Cámara no disponible")
# ---------------- Load key + metadata ----------------------------------------
root.update()  # ensure dialogs have a valid parent
CLAVE_AES = cargar_o_crear_clave()
metadata = cargar_metadata(CLAVE_AES)
# build registry cache arrays for fast vector math
registered_names = []
registered_encodings = None

def rebuild_registry_cache():
    global registered_names, registered_encodings
    registered_names = []
    encs = []
    for u in metadata.get("usuarios", []):
        if "encoding" not in u:
            continue
        registered_names.append({"nombre": u.get("nombre",""), "id": u.get("id",""), "ciudad": u.get("ciudad",""),"edad": u.get("edad","")})
        encs.append(np.array(u["encoding"], dtype=np.float32))
    if encs:
        registered_encodings = np.vstack(encs)
    else:
        registered_encodings = None

rebuild_registry_cache()
status_lbl.config(text=f"Estado: listo — {len(registered_names)} registros cargados")
# ---------------- Helper: save metadata helper --------------------------------
def save_metadata():
    try:
        guardar_metadata_atomic(metadata, CLAVE_AES)
    except Exception as e:
        print("Warning saving metadata:", e)
# ---------------- Register function (with liveness check) --------------------
from datetime import datetime
def registrar_desde_form():
    global metadata
    nombre = entry_nombre.get().strip()
    identificacion = entry_id.get().strip()
    ciudad = entry_ciudad.get().strip()
    edad = entry_edad.get().strip()
    fecha_registro= datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    if not nombre:
        messagebox.showwarning("Formulario", "Ingrese el nombre.")
        return
    # quick capture
    ret, frame = cam.read()
    if not ret:
        messagebox.showerror("Camara", "No se pudo capturar imagen.")
        return
    # Convert to RGB and detect face(s)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(frame_rgb, model="hog")
    if len(face_locations) == 0:
        messagebox.showwarning("No rostro", "No se detectó rostro. Intenta acercarte.")
        return
    if len(face_locations) > 1:
        messagebox.showwarning("Varios rostros", "Se detectaron varios rostros. Solo 1 por registro.")
        return
    # quick encoding (use same variable name used later)
    encodings = face_recognition.face_encodings(frame_rgb, face_locations, num_jitters=1)
    if not encodings:
        messagebox.showwarning("Error", "No se pudo obtener encoding.")
        return
    # quick similarity check
    if registered_encodings is not None and registered_encodings.size > 0:
        current = encodings[0].astype(np.float32)
        dists = np.linalg.norm(registered_encodings - current, axis=1)
        if dists.size > 0 and np.min(dists) < 0.45:
            idx = int(np.argmin(dists))
            existing = registered_names[idx]
            overwrite = messagebox.askyesno("Usuario similar", f"Se detectó usuario similar: {existing['nombre']}. Sobrescribir?")
            if not overwrite:
                return
            else:
                for i,u in enumerate(metadata.get("usuarios", [])):
                    if u.get("nombre")==existing["nombre"] and u.get("id")==existing["id"]:
                        del metadata["usuarios"][i]
                        break
    # short mandatory liveness check (few frames)
    ok = False
    timeout = 4.0
    t0 = time.time()
    tmp_score = 0.0
    while time.time() - t0 < timeout:
        ret, f2 = cam.read()
        if not ret:
            continue
        small2 = cv2.resize(f2, (0, 0), fx=SCALE, fy=SCALE)
        rgb2 = cv2.cvtColor(small2, cv2.COLOR_BGR2RGB)
        boxes2 = face_recognition.face_locations(rgb2, model="hog")
        if not boxes2:
            continue
        lmarks = face_recognition.face_landmarks(rgb2, [boxes2[0]])
        if not lmarks:
            continue
        # --- Liveness al registrar usuario ---
        frame_small = cv2.resize(f2, (0, 0), fx=SCALE, fy=SCALE)
        frame_gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
        live, p, m, h, s, motion_s, texture_s, depth_s, anti_s = liveness_pro_update(
            lmarks[0],  # landmarks
            boxes2[0],  # bounding box
            frame_gray  # frame en gris ✔
        )
        tmp_score = s
        if tmp_score >= LIVENESS_SCORE_THRESHOLD:
            ok = True
            break
    if not ok:
        messagebox.showerror("Error", "No se detectó vida real. Intenta parpadear o mover ligeramente la cabeza.")
        return
    # --- AQUI: guardar encoding y hora (usa 'encodings' consistente) ---
    enc = encodings[0].astype(np.float32).tolist()
    user = {
        "nombre": nombre,
        "id": identificacion,
        "ciudad": ciudad,
        "edad": edad,
        "encoding": enc,
        "hora_registro": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    metadata.setdefault("usuarios", []).append(user)
    save_metadata()  # guarda con la función helper existente
    rebuild_registry_cache()  # actualiza cache de búsqueda
    status_lbl.config(text=f"Estado: listo — {len(registered_names)} registros cargados")
    messagebox.showinfo("Registro", f"Usuario '{nombre}' registrado correctamente.")
# ---------------- Admin window (protected) -----------------------------------
def abrir_admin():
    pwd = simple_password_dialog("Admin", "Ingrese la contraseña maestra (admin):")
    if pwd is None:
        return
    # verify by attempting to decrypt CLAVE_FILE content
    try:
        with open(CLAVE_FILE, "rb") as f:
            raw = f.read()
            salt, nonce, tag, cifrado = raw[:16], raw[16:28], raw[28:44], raw[44:]
        clave_derivada = derivar_clave(pwd, salt)
        _ = descifrar_datos(nonce, cifrado, tag, clave_derivada)
    except Exception:
        messagebox.showerror("Error", "Contraseña de administrador inválida.")
        return
    win = tk.Toplevel(root)
    win.title("Administrar registros")
    win.geometry("620x420")
    cols = ("Nombre", "ID", "Ciudad","Edad")
    tree = ttk.Treeview(win, columns=cols, show="headings", selectmode="browse")
    for c in cols:
        tree.heading(c, text=c)
        tree.column(c, width=180)
    tree.pack(fill="both", expand=True, padx=10, pady=10)
    for u in metadata.get("usuarios", []):
        tree.insert("", tk.END, iid=str(id(u)), values=(u.get("nombre"), u.get("id"), u.get("ciudad"), u.get("edad")))
    def eliminar():
        sel = tree.selection()
        if not sel:
            return
        iid = sel[0]
        vals = tree.item(iid, "values")
        nombre = vals[0]
        # remove match
        for i,u in enumerate(metadata.get("usuarios", [])):
            if u.get("nombre")==vals[0] and u.get("id")==vals[1]:
                del metadata["usuarios"][i]
                break
        save_metadata(); rebuild_registry_cache()
        tree.delete(iid)
        messagebox.showinfo("Eliminar", f"Usuario '{nombre}' eliminado.")
    def editar():
        sel = tree.selection()
        if not sel: return
        iid = sel[0]; vals = tree.item(iid,"values")
        idx = None
        for i,u in enumerate(metadata.get("usuarios", [])):
            if u.get("nombre")==vals[0] and u.get("id")==vals[1]:
                idx = i; break
        if idx is None:
            messagebox.showerror("Error", "Registro no encontrado.")
            return
        u = metadata["usuarios"][idx]
        top = tk.Toplevel(win); top.title("Editar registro")
        tk.Label(top, text="Nombre:").grid(row=0,column=0); e1=tk.Entry(top); e1.grid(row=0,column=1); e1.insert(0,u.get("nombre",""))
        tk.Label(top, text="ID:").grid(row=1,column=0); e2=tk.Entry(top); e2.grid(row=1,column=1); e2.insert(0,u.get("id",""))
        tk.Label(top, text="Ciudad:").grid(row=2,column=0); e3=tk.Entry(top); e3.grid(row=2,column=1); e3.insert(0,u.get("ciudad",""))
        tk.Label(top, text="Edad:").grid(row=3,column=0); e4=tk.Entry(top); e4.grid(row=2,column=1); e4.insert(0,u.get("edad",""))
        tk.Label(top, text="hora_registro:").grid(row=4,column=0); e5=tk.Entry(top); e5.grid(row=0,column=1); e5.insert(0,u.get("time",""))
        def save_edit():
            u["nombre"]=e1.get().strip(); u["id"]=e2.get().strip(); u["ciudad"]=e3.get().strip();u["edad"]=e4.get().strip()
            save_metadata(); rebuild_registry_cache(); tree.item(iid, values=(u["nombre"], u["id"], u["ciudad"],u["edad"])); top.destroy(); messagebox.showinfo("Editar","Guardado")
        tk.Button(top, text="Guardar", command=save_edit).grid(row=3,column=0,columnspan=2,pady=8)
    btnf = tk.Frame(win); btnf.pack(pady=8)
    tk.Button(btnf, text="Eliminar seleccionado", command=eliminar).pack(side="left", padx=8)
    tk.Button(btnf, text="Editar seleccionado", command=editar).pack(side="left", padx=8)
# ---------------- Recognition loop (main) ------------------------------------
frame_counter = 0
last_imgtk = None
running = True

def actualizar_video():
    global frame_counter, last_imgtk, running
    global liveness_parpadeo, liveness_micromov, liveness_cabeza, liveness_score
    if not running:
        return
    ret, frame = cam.read()
    if not ret:
        root.after(30, actualizar_video)
        return
    display = frame.copy()
    frame_counter += 1
    # Procesar cada FRAME_SKIP frames
    if frame_counter % FRAME_SKIP == 0:
        # ---- REDUCIR FRAME (más rápido y preciso para liveness) ----
        small = cv2.resize(frame, (0,0), fx=SCALE, fy=SCALE)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        # ---- DETECCIÓN DE CARA ----
        locations = face_recognition.face_locations(rgb_small, model="hog")
        encodings = face_recognition.face_encodings(rgb_small, locations, num_jitters=1)
        # -------------------- LIVENESS + SPOOFING --------------------
        if len(locations) > 0 and (frame_counter % LIVENESS_EVERY == 0):
            landmarks_all = face_recognition.face_landmarks(rgb_small, [locations[0]])
            if landmarks_all:
                # AHORA SE PASA EL small_gray COMO TERCER PARAMETRO ✔✔✔
                (
                    live,
                    p, m, h, s,
                    motion_s,
                    texture_s,
                    depth_s,
                    anti_score
                ) = liveness_pro_update(
                    landmarks_all[0],  # landmarks
                    locations[0],  # caja de la cara
                    small_gray  # frame reducido EN GRIS ✔
                )
                # actualizar barras
                bar_parp['value'] = min(p, bar_parp['maximum'])
                bar_micro['value'] = min(m, bar_micro['maximum'])
                bar_head['value'] = min(h, bar_head['maximum'])
                bar_global['value'] = min(s, bar_global['maximum'])
            else:
                # Si no hay landmarks decay visual
                bar_parp['value'] *= 0.95
                bar_micro['value'] *= 0.95
                bar_head['value'] *= 0.95
                bar_global['value'] *= 0.95
        # -------------------- RECOGNITION --------------------
        if (
            registered_encodings is not None
            and registered_encodings.size > 0
            and len(encodings) > 0
        ):
            for (top, right, bottom, left), enc in zip(locations, encodings):
                # transformar a tamaño original
                top_o, right_o, bottom_o, left_o = [
                    int(v / SCALE) for v in (top, right, bottom, left)
                ]
                enc_f32 = enc.astype(np.float32)
                dists = np.linalg.norm(registered_encodings - enc_f32, axis=1)
                name = "Desconocido"
                if dists.size > 0:
                    idx = int(np.argmin(dists))
                    # verifica si realmente coincide
                    if dists[idx] < 0.45:
                        candidate = registered_names[idx]
                        # solo reconoce si está vivo
                        if liveness_score >= LIVENESS_SCORE_THRESHOLD:
                            name = candidate["nombre"]
                        else:
                            name = "ANTISPOOF ALERT"
                # dibujar caja
                cv2.rectangle(display, (left_o, top_o), (right_o, bottom_o), (0,200,0), 2)
                cv2.putText(
                    display,
                    name,
                    (left_o, top_o - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,200,0),
                    2
                )
        else:
            # dibujar cajas sin reconocimiento
            for (top, right, bottom, left) in locations:
                top_o, right_o, bottom_o, left_o = [
                    int(v / SCALE) for v in (top, right, bottom, left)
                ]
                cv2.rectangle(display, (left_o, top_o), (right_o, bottom_o), (180,180,0), 1)
    # -------------------- RENDER A TKINTER --------------------
    try:
        img = Image.fromarray(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        last_imgtk = imgtk
        if lbl_video.winfo_exists() and root.winfo_exists():
            lbl_video.configure(image=imgtk)
    except tk.TclError:
        running = False
        return
    except Exception as e:
        print("Warning render:", e)
    if running:
        root.after(30, actualizar_video)
# ---------------- Terminar registro (button) --------------------------------
def terminar_registro():
    global running
    if messagebox.askyesno("Terminar", "¿Deseas terminar el registro y cerrar la aplicación?"):
        running = False
        save_metadata()
        try: cam.release()
        except: pass
        try: cv2.destroyAllWindows()
        except: pass
        root.destroy()
# ---------------- Graceful close -------------------------------------------
def on_close():
    global running
    running = False
    save_metadata()
    try: cam.release()
    except: pass
    try: cv2.destroyAllWindows()
    except: pass
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)
# ---------------- Bind UI buttons ------------------------------------------
btn_registrar.config(command=registrar_desde_form)
btn_admin.config(command=abrir_admin)
btn_terminar.config(command=terminar_registro)
# ---------------- Start loop -------------------------------------------------
root.after(100, actualizar_video)
root.mainloop()