from flask import Flask, render_template, request, redirect, url_for,session
import sqlite3
import sqlite3
import cv2
import os
from flask import Flask,request,render_template,redirect,session,url_for
from datetime import date
from datetime import datetime
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import joblib
import cv2
import numpy as np
import time
import serial
from flask import Flask, redirect, url_for, request, render_template,session,flash,redirect, url_for, session,flash
from werkzeug.utils import secure_filename
import cv2
import matplotlib.pyplot as plt
import numpy as np
from gfpgan import GFPGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
from skimage import exposure
from tqdm import tqdm

# GFPGAN / Real-ESRGAN imports
from gfpgan import GFPGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

# Metrics
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from skimage import exposure


app = Flask(__name__)
app.secret_key = '1a2b3c4d5e'


face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')



DATABASE = "database.db"


# -------------------------------
# Quality Enhancement Function
# -------------------------------
def enhance_quality(img):
    """
    Enhance image quality: sharpness, denoise, brightness/contrast
    """
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    # 1. Sharpening filter
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(img, -1, kernel)

    # 2. Denoise (bilateral filter preserves edges)
    denoised = cv2.bilateralFilter(sharpened, d=9, sigmaColor=75, sigmaSpace=75)

    # 3. Histogram equalization for contrast improvement
    if len(denoised.shape) == 3 and denoised.shape[2] == 3:
        img_yuv = cv2.cvtColor(denoised, cv2.COLOR_BGR2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        result = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    else:
        result = cv2.equalizeHist(denoised)

    # 4. Gamma correction (<1 brighter, >1 darker)
    result = exposure.adjust_gamma(result, gamma=0.9)

    return result


def enhance_qualityvid(img):
    """
    img: BGR uint8 numpy array
    returns enhanced BGR uint8 numpy array
    """
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    # 1. Sharpen
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(img, -1, kernel)

    # 2. Denoise (bilateral)
    denoised = cv2.bilateralFilter(sharpened, d=9, sigmaColor=75, sigmaSpace=75)

    # 3. Histogram equalization on Y channel
    if denoised.ndim == 3 and denoised.shape[2] == 3:
        img_yuv = cv2.cvtColor(denoised, cv2.COLOR_BGR2YUV)
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
        result = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    else:
        result = cv2.equalizeHist(denoised)

    # 4. Gamma correction (slight brighten)
    result = exposure.adjust_gamma(result, gamma=0.95)
    result = (result * 255).clip(0, 255).astype(np.uint8) if result.dtype != np.uint8 else result

    return result


# -------------------------------
# Load Real-ESRGAN (background enhancer)
# -------------------------------
bg_model = RRDBNet(
    num_in_ch=3,
    num_out_ch=3,
    num_feat=64,
    num_block=23,
    num_grow_ch=32,
    scale=2
)

bg_upsampler = RealESRGANer(
    scale=2,
    model_path='RealESRGAN_x2plus.pth',
    model=bg_model,
    tile=0,
    tile_pad=10,
    pre_pad=0,
    half=False   # <<< fixes reflection_pad2d error
)

# -------------------------------
# Load GFPGAN (face restorer)
# -------------------------------
gfpganer = GFPGANer(
    model_path='GFPGANv1.4.pth',
    upscale=2,
    arch='clean',
    channel_multiplier=2,
    bg_upsampler=bg_upsampler
)

#### extract the face from an image
def extract_faces(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_points = face_detector.detectMultiScale(gray, 1.3, 5)
    return face_points
    
def affender():
    if 'face_recognition_model.pkl' not in os.listdir('static'):
        return render_template('login.html') 

    cap = cv2.VideoCapture('./static/restored.mp4')
    ret = True
    idc=""
    while True:
        # Read a frame from the camera
        ret, frame = cap.read()
        
        # Convert the frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces in the grayscale frame
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        
        # Draw rectangles around the detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            face = cv2.resize(frame[y:y+h,x:x+w], (50, 50))
            identified_person = identify_face(face.reshape(1,-1))[0]
            if (idc!=identified_person):
                #add_affender(identified_person)
                idc=identified_person
                print(idc)
                #return render_template('result.html',totalreg1=totalreg(),datetoday3=datetoday2)
            
            cv2.putText(frame,f'{identified_person}',(x + 6, y - 6),cv2.FONT_HERSHEY_SIMPLEX,1,(255, 0, 20),2)
            # img, name, , , 1, (255, 255, 255), 2

        # Display the resulting frame
        cv2.imshow('Face Check', frame)
        cv2.putText(frame,'hello',(30,30),cv2.FONT_HERSHEY_COMPLEX,2,(255, 255, 255))
        
    # Wait for the user to press 'q' to quit
        if cv2. waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return idc

def affender1():
    if 'face_recognition_model.pkl' not in os.listdir('static'):
        return render_template('login.html') 

    cap = cv2.VideoCapture('./static/restored_final.png')
    ret = True
    idc=""
    frame = cv2.imread('./static/restored_final.png')
    print("readed image")
    print(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        face = cv2.resize(frame[y:y+h,x:x+w], (50, 50))
        identified_person = identify_face(face.reshape(1,-1))[0]
        if (idc!=identified_person):
            #add_affender(identified_person)
            idc=identified_person
            print(idc)
            #return render_template('result.html',totalreg1=totalreg(),datetoday3=datetoday2)
            
        cv2.putText(frame,f'{identified_person}',(x + 6, y - 6),cv2.FONT_HERSHEY_SIMPLEX,1,(255, 0, 20),2)
            # img, name, , , 1, (255, 255, 255), 2

        # Display the resulting frame
    cv2.imshow('Face Check', frame)
    cv2.putText(frame,'hello',(30,30),cv2.FONT_HERSHEY_COMPLEX,2,(255, 255, 255))
    # Wait for the user to press 'q' to quit
    time.sleep(3)
    
    return idc

#### Identify face using ML model
def identify_face(facearray):
    model = joblib.load('static/face_recognition_model.pkl')
    return model.predict(facearray)

#### A function which trains the model on all the faces available in faces folder
def train_model():
    faces = []
    labels = []
    userlist = os.listdir('static/faces')
    for user in userlist:
        for imgname in os.listdir(f'static/faces/{user}'):
            img = cv2.imread(f'static/faces/{user}/{imgname}')
            resized_face = cv2.resize(img, (50, 50))
            faces.append(resized_face.ravel())
            labels.append(user)
    faces = np.array(faces)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(faces,labels)
    joblib.dump(knn,'static/face_recognition_model.pkl')

def recolor(fname):
    print("Models loading...")
    net= cv2.dnn.readNetFromCaffe('colorization_deploy_v2.prototxt', "colorization_release_v2.caffemodel")
    pts= np.load('pts_in_hull.npy')
    class8 = net.getLayerId("class8_ab")
    conv8 =  net.getLayerId("conv8_313_rh")
    pts = pts.transpose().reshape(2,313,1,1)
    net.getLayer(class8).blobs = [pts.astype("float32")]
    net.getLayer(conv8).blobs =  [np.full([1,313],2.606,dtype='float32')]
    image = cv2.imread(fname)
    scaled = image.astype("float32")/255.0
    lab = cv2.cvtColor(scaled,cv2.COLOR_BGR2LAB)
    resized = cv2.resize(lab,(224,224))
    L = cv2.split(resized)[0]
    L -= 50
    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0, :, :, :].transpose((1,2,0))

    ab = cv2.resize(ab, (image.shape[1],image.shape[0]))
    L = cv2.split(lab)[0]
    colorized = np.concatenate((L[:,:,np.newaxis], ab), axis=2)
    colorized = cv2.cvtColor(colorized,cv2.COLOR_LAB2BGR)
    colorized = np.clip(colorized,0,1)
    colorized = (255 * colorized).astype("uint8")
    cv2.imwrite("static/colored.jpg",colorized)
    
def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

@app.route("/about")
def about():
    return render_template('about.html')

@app.route("/contact")
def contact():
    return render_template('contact.html')

@app.route("/",methods=["GET", "POST"])
def index():
    
    if request.method=='POST':
        un=request.form['username']
        pwd=request.form['password']
        if un=="admin" and pwd=="admin":
            return redirect(url_for("dashboard"))
            
    return render_template("index.html")

@app.route("/login",methods=["GET", "POST"])
def login():
    if request.method=='POST':
        un=request.form['username']
        pwd=request.form['password']
        if un=="admin" and pwd=="admin":
            session['admin_id']=un
            return redirect(url_for("index"))
            
    return render_template("login.html")

@app.route("/cctv1",methods=["GET", "POST"])
def cctv1():
    if request.method == 'POST':
        # Get the file from post request
        f = request.files['file']
        print('testing')

        # Save the file to ./uploads
        basepath = os.path.dirname(__file__)
        file_path = os.path.join(
            basepath, 'static/uploads', secure_filename(f.filename))
        f.save(file_path)
        # -----------------------
        # Configuration
        # -----------------------
        INPUT_VIDEO = file_path            # change to your input video
        OUTPUT_VIDEO = "static/restored_video.mp4"        # output filename
        GFPGAN_MODEL = "GFPGANv1.4.pth"
        ESRGAN_MODEL = "RealESRGAN_x2plus.pth"
        UPSCALE = 2            # 1 = no upscaling, 2 = 2x (must match RealESRGAN model scale)
        FRAME_SKIP = 1         # process every FRAME_SKIP-th frame (1 -> all frames)
        WRITE_UPSCALED = False # If True, write upscaled frames (size * UPSCALE). If False, write same size as input.
        USE_GPU = True         # set False to force CPU (may be very slow)
        PROGRESS = True        # show a progress bar
        # -----------------------
        # Build Real-ESRGAN upsampler
        # -----------------------
        print("Initializing Real-ESRGAN model...")
        bg_model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=UPSCALE
        )

        # half=False to avoid reflection_pad2d "Half" runtime error on CPU/unsupported GPUs
        bg_upsampler = RealESRGANer(
            scale=UPSCALE,
            model_path=ESRGAN_MODEL,
            model=bg_model,
            tile=0,
            tile_pad=10,
            pre_pad=0,
            half=False
        )

        # -----------------------
        # Build GFPGANer
        # -----------------------
        print("Initializing GFPGAN model...")
        gfpganer = GFPGANer(
            model_path=GFPGAN_MODEL,
            upscale=UPSCALE,
            arch='clean',
            channel_multiplier=2,
            bg_upsampler=bg_upsampler
        )

        # -----------------------
        # Open input video
        # -----------------------
        cap = cv2.VideoCapture(INPUT_VIDEO)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video file: {INPUT_VIDEO}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Determine output frame size
        if WRITE_UPSCALED:
            out_w, out_h = width * UPSCALE, height * UPSCALE
        else:
            out_w, out_h = width, height

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # mp4
        out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps / FRAME_SKIP, (out_w, out_h))

        print(f"Input: {INPUT_VIDEO} ({width}x{height}), frames: {total_frames}, fps: {fps}")
        print(f"Output: {OUTPUT_VIDEO} ({out_w}x{out_h}), frame skip every {FRAME_SKIP} frames")

        # -----------------------
        # Process frames
        # -----------------------
        frame_idx = 0
        processed = 0
        psnr_sum = 0.0
        ssim_sum = 0.0

        iterator = range(total_frames)
        if PROGRESS:
            iterator = tqdm(range(total_frames), desc="Processing frames", unit="frame")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % FRAME_SKIP != 0:
                frame_idx += 1
                continue

            # Input frame (BGR uint8)
            input_frame = frame.copy()

            # Run GFPGAN + RealESRGAN enhancement
            # The GFPGANer.enhance expects BGR input, returns (cropped_faces, restored_faces, restored_img)
            try:
                _, _, restored = gfpganer.enhance(
                    input_frame,
                    has_aligned=False,
                    only_center_face=False,
                    paste_back=True
            )
            except Exception as e:
                # If any frame fails, fallback to original
                print(f"\nWarning: enhancement failed on frame {frame_idx}: {e}")
                restored = input_frame.copy()

            # Post-process enhancement
            restored = enhance_quality(restored)

            # If writing un-upscaled output but UPSCALE>1, resize restored back to original size for writing/comparison
            if not WRITE_UPSCALED and (restored.shape[1] != width or restored.shape[0] != height):
                restored_to_write = cv2.resize(restored, (width, height), interpolation=cv2.INTER_LINEAR)
            else:
                restored_to_write = restored

            # Compute PSNR / SSIM between original frame and restored (resized to same size)
            try:
                ref_gray = cv2.cvtColor(input_frame, cv2.COLOR_BGR2GRAY)
                restored_gray = cv2.cvtColor(restored_to_write, cv2.COLOR_BGR2GRAY)

                # convert to float in [0,255] for skimage functions (they accept uint8 but keep consistent)
                psnr_val = compare_psnr(ref_gray, restored_gray, data_range=255)
                ssim_val = compare_ssim(ref_gray, restored_gray, data_range=255)
            except Exception as e:
                print(f"\nWarning: metrics failed on frame {frame_idx}: {e}")
                psnr_val = 0.0
                ssim_val = 0.0

            psnr_sum += psnr_val
            ssim_sum += ssim_val
            processed += 1

            # Write frame to output
            out.write(restored_to_write)

            frame_idx += 1
            if PROGRESS:
                iterator.update(1)

        # Release resources
        cap.release()
        out.release()
        if PROGRESS:
            iterator.close()

        # Final metrics
        if processed > 0:
            avg_psnr = psnr_sum / processed
            avg_ssim = ssim_sum / processed
        else:
            avg_psnr = 0.0
            avg_ssim = 0.0

        print(f"\nProcessed frames: {processed}")
        print(f"Average PSNR: {avg_psnr:.2f} dB")
        print(f"Average SSIM: {avg_ssim:.4f}")

        print("Done. Output saved to:", OUTPUT_VIDEO)
        try:
            if(session["admin_id"]=="admin"):
                affender()
        except:
            print("")

        



        return render_template("uploadvid.html",fname=f.filename)
            
    return render_template("uploadvid.html")


@app.route("/recolor",methods=["GET", "POST"])
def recolor1():
    if request.method == 'POST':
        # Get the file from post request
        f = request.files['file']
        print('testing')

        # Save the file to ./uploads
        basepath = os.path.dirname(__file__)
        file_path = os.path.join(
            basepath, 'static/uploads', secure_filename(f.filename))
        f.save(file_path)
        recolor(file_path)
        return render_template("uploadgray.html",fname=f.filename)
            
    return render_template("uploadgray.html")


@app.route("/cctv",methods=["GET", "POST"])
def cctv():
    if request.method == 'POST':
        # Get the file from post request
        f = request.files['file']
        print('testing')

        # Save the file to ./uploads
        basepath = os.path.dirname(__file__)
        file_path = os.path.join(
            basepath, 'static/uploads', secure_filename(f.filename))
        f.save(file_path)
        input_img = cv2.imread(file_path, cv2.IMREAD_COLOR)
        # -------------------------------
        # Enhance with GFPGAN + RealESRGAN
        # -------------------------------
        _, _, restored_img = gfpganer.enhance(
            input_img,
            has_aligned=False,
            only_center_face=False,
            paste_back=True
            )
        # Apply additional image quality enhancement
        restored_img = enhance_quality(restored_img)
        # Save output
        cv2.imwrite("static/restored_final.png", restored_img)
        # -------------------------------
        # Show comparison
        # -------------------------------
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.title("Original Blurred")
        plt.imshow(cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.subplot(1, 2, 2)
        plt.title("Restored + Enhanced")
        plt.imshow(cv2.cvtColor(restored_img, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.show()
        try:
            if(session["admin_id"]=="admin"):
                affender1()
        except:
            print("")


        return render_template("upload.html",fname=f.filename)
            
    return render_template("upload.html")

@app.route("/result")
def result():
    idc=affender()
    return render_template("index.html")
    
@app.route("/dashboard")
def dashboard():
    conn = get_db()
    cursor = conn.execute("SELECT COUNT(*) as total FROM criminals")
    total_criminals = cursor.fetchone()["total"]
    conn.close()
    return render_template("dashboard.html", total_criminals=total_criminals)

@app.route("/criminals")
def criminal_list():
    conn = get_db()
    criminals = conn.execute("SELECT * FROM criminals").fetchall()
    conn.close()
    return render_template("manageuser.html", criminals=criminals)

@app.route("/add", methods=["GET", "POST"])
def add_criminal():
    if request.method == "POST":
        name = request.form["name"]
        name1=name
        phone = request.form["phone"]
        email = request.form["email"]
        address = request.form["adrs"]
        gender = request.form["gender"]
        age = request.form["age"]
        crime = request.form["crime"]
        userimagefolder = 'static/faces/'+name+'_'+str(phone)
        if not os.path.isdir(userimagefolder):
            os.makedirs(userimagefolder)
        cap = cv2.VideoCapture(0)
        i,j = 0,0
        while 1:
            _,frame = cap.read()
            faces = extract_faces(frame)
            for (x,y,w,h) in faces:
                cv2.rectangle(frame,(x, y), (x+w, y+h), (255, 0, 20), 2)
                cv2.putText(frame,f'Images Captured: {i}/50',(30,30),cv2.FONT_HERSHEY_SIMPLEX,1,(255, 0, 20),2,cv2.LINE_AA)
                if j%10==0:
                    name = name1+'_'+str(i)+'.jpg'
                    cv2.imwrite(userimagefolder+'/'+name,frame[y:y+h,x:x+w])
                    i+=1
                j+=1
            if j==500:
                break
            cv2.imshow('Adding new User',frame)
            if cv2.waitKey(1)==27:
                break
        cap.release()
        cv2.destroyAllWindows()
        print('Training Model')
        train_model()
        conn = get_db()
        conn.execute("INSERT INTO criminals (name,phone,email,address,gender, age, crime) VALUES (?, ?, ?, ?, ?, ?, ?)", 
                     (name1,phone,email,address,gender, age, crime))
        conn.commit()
        conn.close()
        return redirect(url_for("add_criminal"))
    return render_template("register.html")

@app.route("/edit/<int:id>", methods=["GET", "POST"])
def edit_criminal(id):
    conn = get_db()
    criminal = conn.execute("SELECT * FROM criminals WHERE id=?", (id,)).fetchone()
    if request.method == "POST":
        name = request.form["name"]
        name1=name
        phone = request.form["phone"]
        email = request.form["email"]
        address = request.form["adrs"]
        gender = request.form["gender"]
        age = request.form["age"]
        crime = request.form["crime"]
        conn.execute("UPDATE criminals SET name=?,phone=?,email=?,address=?,gender=?, age=?, crime=? WHERE id=?", 
                     (name,phone,email,address,gender, age, crime, id))
        conn.commit()
        conn.close()
        return redirect(url_for("criminal_list"))
    conn.close()
    return render_template("edit_criminal.html", criminal=criminal)

@app.route("/delete/<int:id>")
def delete_criminal(id):
    conn = get_db()
    conn.execute("DELETE FROM criminals WHERE id=?", (id,))
    conn.commit()
    conn.close()
    return redirect(url_for("criminal_list"))

@app.route('/logout')
def admin_logout():
    session.clear()
    return redirect(url_for('index'))

if __name__ == "__main__":
    # Initialize database if not exists
    conn = sqlite3.connect(DATABASE)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS criminals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        phone INTEGER,
        email TEXT NOT NULL,
        address TEXT NOT NULL,
        gender TEXT NOT NULL,
        age INTEGER,
        crime TEXT NOT NULL
    )
    """)
    conn.close()
    app.run(debug=True)
