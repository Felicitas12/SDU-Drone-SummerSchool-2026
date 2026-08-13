import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


def detect_animal_contours(image_path, min_area=500, show_plot=True):
    # 1. Caricamento Immagine
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Errore: Impossibile leggere {image_path}")
        return False

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 2. Scala di Grigi e Sfocatura forte
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)

    # 3. Contrasto (Binary Thresholding)
    _, binary_mask = cv2.threshold(blurred, 170, 255, cv2.THRESH_BINARY)

    # 4. Pulizia e fusione (Morfologia Avanzata)
    # A: Pennello piccolo (5x5) per cancellare il rumore
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_small)

    # B: Pennello grande (45x45) per fondere i 3 pezzi dell'animale in uno solo
    kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    mask_cleaned = cv2.morphologyEx(mask_opened, cv2.MORPH_CLOSE, kernel_large)

    # 5. Ricerca Contorni sulla maschera finale fusa
    contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sightings = 0

    for cnt in contours:
        # STEP 1: Calcolo dell'area del contorno. Quanto è grande la macchia.
        area = cv2.contourArea(cnt)

        # STEP 2: Filtraggio. Ignoriamo le macchie troppo piccole (rumore) usando 'min_area'.
        if area > min_area:
            sightings += 1

            # STEP 3: Bounding Box. Creiamo un rettangolo dritto attorno all'animale per poterlo ritagliare dopo.
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame_rgb, (x, y), (x + w, y + h), (0, 255, 0), 3)

            # Features

            # Il perimetro (arcLength) calcola la lunghezza del contorno esterno.
            perimetro = cv2.arcLength(cnt, True)
            circolarita = 0
            if perimetro > 0:
                # La circolarità è una formula matematica che restituisce un valore vicino a 1 se l'oggetto è un cerchio perfetto.
                circolarita = (4 * np.pi * area) / (perimetro ** 2)

            # I "Momenti" (cv2.moments) sono medie pesate dell'intensità dei pixel dell'oggetto.
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                # Usiamo i momenti grezzi per trovare il centro esatto (baricentro) della macchia.
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(frame_rgb, (cx, cy), 5, (255, 0, 0), -1)

            # I 7 momenti di Hu sono 7 valori matematici
            hu_moments = cv2.HuMoments(M).flatten()

            # Stampa
            print(f"Animale {sightings}: Area={area}, Perimetro={perimetro:.2f}, Circolarità={circolarita:.2f}")

            # Isoliamo l'animale dall'immagine originale per classificarlo.
            animal_roi = frame[y:y + h, x:x + w]

    # VISUALIZZAZIONE DEI RISULTATI
    if show_plot:
        # Creiamo una finestra
        plt.figure(figsize=(15, 10))

        #  4 spazi--ora facciamo il 1 spazio
        plt.subplot(2, 2, 1)
        plt.title("1. Sfocatura Forte")
        # Mostriamo l'immagine 'blurred' applicando una mappa di colori a scala di grigi
        plt.imshow(blurred, cmap='gray')
        plt.axis('off')  # Nascondiamo gli assi con i numeri

        # 2 spazio
        plt.subplot(2, 2, 2)
        plt.title("2. Soglia di Luminosità (Threshold > 150)")
        plt.imshow(binary_mask, cmap='gray')
        plt.axis('off')

        # 3 spazio
        plt.subplot(2, 2, 3)
        plt.title("3. Maschera Fusa (Pennello 45x45)")
        plt.imshow(mask_cleaned, cmap='gray')
        plt.axis('off')

        # 4 spazio
        plt.subplot(2, 2, 4)
        # numero di animali trovati
        plt.title(f"4. Risultato: {sightings} Animale/i (Rettangolo e Baricentro)")
        # Mostriamo l'immagine originale a colori con il rettangolo e il baricentro disegnati sopra
        plt.imshow(frame_rgb)
        plt.axis('off')

        # Questa funzione ottimizza in automatico gli spazi tra i vari riquadri per non farli sovrapporre
        plt.tight_layout()

        # Questo comando apre la finestra
        plt.show()

    # numero di animali contati
    return sightings


if __name__ == '__main__':
    # Inserire l'immagine
    test_image = "taken_photos/Img2.jpg"

    print(f"Avvio test di rilevamento basato su contrasto su: {test_image}")

    # Controllo di sicurezza: verifichiamo che il file esista davvero prima di far partire l'analisi,
    # così evitiamo che il programma vada in crash se abbiamo sbagliato a scrivere il nome
    if os.path.exists(test_image):
        # Chiamiamo la nostra funzione passandole l'immagine e dicendole di scartare le macchie sotto i 500 pixel
        animali_trovati = detect_animal_contours(test_image, min_area=500, show_plot=True)
        # Stampiamo il risultato finale
        print(f"Test completato. Contorni validi trovati: {animali_trovati}")
    else:
        # Se il file non c'è, avvisiamo l'utente
        print(f"ERRORE: L'immagine '{test_image}' non si trova nel percorso specificato.")