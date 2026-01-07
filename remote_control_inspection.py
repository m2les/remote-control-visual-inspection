import argparse
import os
import cv2
import numpy as np
from sklearn.neighbors import NearestNeighbors
import time
import RPi.GPIO as GPIO
from picamera2 import Picamera2


TAU_IOU_OK = 0.95 
TAU_MATCH_OK = 0.05 
TAU_HD_OK = 15.0


def get_pilot_mask_and_img(path):
    """
    Wczytuje obraz, wykonuje wstępną segmentację pilota z tła oraz zwraca:
    - crop_mask: maskę binarną obszaru pilota po wstępnym obrocie i przycięciu,
    - crop_img: odpowiadający jej wycinek obrazu RGB.

    Funkcja realizuje szybkie „ustandaryzowanie” orientacji obiektu:
    pilot jest obracany tak, aby był w przybliżeniu pionowo, co ułatwia
    dalsze dopasowanie geometryczne do wzorca.
    """
    # Wczytanie obrazu wejściowego
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Nie mogę wczytać obrazu: {path}")

    # Konwersja do skali szarości i lekkie wygładzenie (redukcja szumu)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Segmentacja obiektu metodą Otsu (binary inverse: obiekt jako białe)
    # Założenie: tło jest jaśniejsze lub istnieje kontrast obiekt–tło.
    _, binar = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Ekstrakcja konturów zewnętrznych; największy kontur traktujemy jako obrys pilota
    cnts, _ = cv2.findContours(
        binar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not cnts:
        raise ValueError(f"Brak konturów na obrazie: {path}")
    cnt = max(cnts, key=cv2.contourArea)

    # Budowa maski binarnej pilota na podstawie największego konturuS
    mask = np.zeros_like(binar)
    cv2.drawContours(mask, [cnt], -1, 255, -1)

    # Wstępne „wyprostowanie” obiektu:
    # minimalny prostokąt otaczający (minAreaRect) daje orientację konturu.
    # Dobór kąta zależy od tego, czy prostokąt jest „poziomy” czy „pionowy”.
    (cx, cy), (w, h), angle = cv2.minAreaRect(cnt)
    if w >= h:
        rot_angle = angle - 90
    else:
        rot_angle = angle

    # Obrót maski i obrazu wokół środka prostokąta
    # Dla maski używamy INTER_NEAREST, żeby nie rozmywać wartości binarnych.
    M = cv2.getRotationMatrix2D((cx, cy), rot_angle, 1.0)
    rot_mask = cv2.warpAffine(
        mask, M,
        (mask.shape[1], mask.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    rot_img = cv2.warpAffine(
        img, M,
        (img.shape[1], img.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255) # białe tło dla obszarów „poza obrazem”
    )

    # Przycięcie do minimalnego bounding boxa maski (ekstrakcja samego pilota)
    ys, xs = np.where(rot_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError(f"Nie udało się wyciąć pilota: {path}")
    y1, y2 = ys.min(), ys.max() + 1
    x1, x2 = xs.min(), xs.max() + 1

    crop_mask = rot_mask[y1:y2, x1:x2]
    crop_img = rot_img[y1:y2, x1:x2]

    return crop_mask, crop_img


def center_on_canvas(mask, img, canvas_shape):
    """
    Umieszcza wycięty obiekt (maskę i obraz) na docelowym „płótnie” o stałym rozmiarze.
    Centrowanie ułatwia porównywanie i dopasowanie obiektów o różnych rozmiarach cropa.

    Zwraca:
    - canvas_mask: maska w rozmiarze (H, W),
    - canvas_img: obraz RGB w rozmiarze (H, W, 3), z białym tłem.
    """
    H, W = canvas_shape
    h, w = mask.shape

    # Przygotowanie pustych buforów docelowych
    canvas_mask = np.zeros((H, W), np.uint8)
    canvas_img = np.full((H, W, 3), 255, np.uint8)

    # Obliczenie przesunięcia tak, aby obiekt był wycentrowany
    off_y = (H - h) // 2
    off_x = (W - w) // 2

    # Wklejenie maski i obrazu w środek canvasu
    canvas_mask[off_y:off_y + h, off_x:off_x + w] = mask
    canvas_img[off_y:off_y + h, off_x:off_x + w] = img

    return canvas_mask, canvas_img


def sample_edge_points(mask, max_points=500):
    """
    Próbuje zamienić kontur maski na zbiór punktów (próbkowanie krawędzi).
    Punkty te są później używane w estymacji transformacji (ICP / nearest neighbors).

    max_points ogranicza liczbę punktów, aby utrzymać stały koszt obliczeń.
    """
    # Krawędzie maski wyznaczone operatorem Canny
    edges = cv2.Canny(mask, 50, 150)
    ys, xs = np.where(edges > 0)
    if len(xs) == 0:
        return None
    # Punkty w konwencji (x, y)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    # Redukcja liczby punktów przez równomierne próbkowanie indeksów
    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points).astype(int)
        pts = pts[idx]
    return pts


def rigid_transform_2d(A, B):
    """
    Wyznacza optymalną transformację sztywną 2D (obrót R i przesunięcie t),
    która najlepiej dopasowuje punkty A do punktów B w sensie najmniejszych kwadratów.
    Brak skali (tylko rotacja + translacja).

    Implementacja oparta o SVD (wariant problemu Procrustesa / Kabsch).
    """
    # Centroidy obu zbiorów punktów
    centroid_A = A.mean(axis=0)
    centroid_B = B.mean(axis=0)

    # Sprowadzenie do postaci z centroidem w (0,0)
    AA = A - centroid_A
    BB = B - centroid_B

    # Macierz kowariancji i dekompozycja SVD
    H = AA.T @ BB
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Korekta przypadku odbicia lustrzanego (det(R) < 0)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Translacja wynikająca z dopasowania centroidów po rotacji
    t = centroid_B - R @ centroid_A
    return R, t


def estimate_transform(mask_src, mask_dst, max_points=1000, iters=15):
    """
    Estymuje macierz transformacji afinicznej 2x3 (bez skali i bez ścinania),
    dopasowując krawędzie mask_src do mask_dst iteracyjną procedurą typu ICP:
    - próbkujemy punkty krawędzi,
    - dopasowujemy najbliższych sąsiadów (NN) w zbiorze docelowym,
    - wyznaczamy najlepszą transformację sztywną i składamy ją z obecną.

    Zwraca:
    - M (2x3) albo None, jeśli nie udało się wyznaczyć punktów krawędzi.
    """
    pts_src = sample_edge_points(mask_src, max_points=max_points)
    pts_dst = sample_edge_points(mask_dst, max_points=max_points)
    if pts_src is None or pts_dst is None:
        return None

    # Indeks NN na punktach docelowych (template / mask_dst)
    nn = NearestNeighbors(n_neighbors=1).fit(pts_dst)

    # Inicjalizacja transformacji: identyczność (brak ruchu)
    M = np.array([[1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0]], dtype=np.float32)

    for _ in range(iters):
        R_M = M[:2, :2]
        t_M = M[:, 2]

        # Transformacja punktów źródłowych bieżącą macierzą (x' = R x + t)
        pts_src_t = pts_src @ R_M.T + t_M  # (N,2)

        # Dopasowanie NN: dla każdego punktu szukamy najbliższego w zbiorze docelowym
        dists, idx = nn.kneighbors(pts_src_t)
        matched_dst = pts_dst[idx[:, 0]]

        # Wyznaczenie poprawki (delta) w postaci rotacji i translacji
        R_delta, t_delta = rigid_transform_2d(pts_src_t, matched_dst)

        # Złożenie transformacji: najpierw aktualna M, potem poprawka delta
        R_new = R_delta @ R_M
        t_new = R_delta @ t_M + t_delta

        M_new = np.zeros((2, 3), dtype=np.float32)
        M_new[:2, :2] = R_new
        M_new[:, 2] = t_new

        # Kryterium stopu: jeśli zmiana jest minimalna, kończymy iteracje
        if np.linalg.norm(M_new - M) < 1e-3:
            M = M_new
            break

        M = M_new

    return M


def apply_transform(mask, img, M, shape):
    """
    Stosuje macierz transformacji M (2x3) do maski i obrazu, zwracając
    wersje wyrównane do docelowego rozmiaru (h, w).

    Dla maski używamy INTER_NEAREST (zachowanie binarności),
    dla obrazu INTER_LINEAR (płynniejsza interpolacja).
    """
    h, w = shape
    aligned_mask = cv2.warpAffine(
        mask, M, (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    aligned_img = cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )
    return aligned_mask, aligned_img


def iou(maskA, maskB):
    """
    Oblicza IoU (Intersection over Union) dla dwóch masek binarnych.
    Miara ta jest używana do oceny globalnego dopasowania obrysu obiektu.
    """
    A = maskA > 0
    B = maskB > 0
    inter = np.logical_and(A, B).sum()
    union = np.logical_or(A, B).sum()
    return inter / union if union > 0 else 0.0


def hausdorff(maskA, maskB):
    """
    Przybliżona, symetryczna odległość Hausdorffa liczona na punktach krawędzi masek.
    Intuicja: „najgorszy” błąd dopasowania krawędzi.

    Implementacja:
    - dla punktów krawędzi A szukamy NN w B i bierzemy maksymalną odległość,
    - analogicznie dla B względem A,
    - wynik to max z obu kierunków.
    """
    edgesA = cv2.Canny(maskA, 50, 150)
    edgesB = cv2.Canny(maskB, 50, 150)

    # Punkty w konwencji (y, x) zwracanej przez np.where; dalej używamy jako współrzędnych 2D
    ptsA = np.column_stack(np.where(edgesA > 0)).astype(np.float32)
    ptsB = np.column_stack(np.where(edgesB > 0)).astype(np.float32)
    if len(ptsA) == 0 or len(ptsB) == 0:
        return 1e9

    # Kierunek A -> B
    nnA = NearestNeighbors(n_neighbors=1).fit(ptsB)
    dA, _ = nnA.kneighbors(ptsA)
    dA = dA.max()

    # Kierunek B -> A
    nnB = NearestNeighbors(n_neighbors=1).fit(ptsA)
    dB, _ = nnB.kneighbors(ptsB)
    dB = dB.max()

    return float(max(dA, dB))


def make_full_overlay(canT_img, canT_mask, alignedX_img, alignedX_mask):
    """
    Buduje obraz diagnostyczny (overlay) prezentujący zgodność obrysu wzorca i testu:
    - obszary tylko w template: pokazane z obrazu template,
    - obszary tylko w teście: pokazane z obrazu testowego,
    - część wspólna: średnia z obu obrazów (wizualizacja „nakładki”),
    - kontury: template na czerwono, test na zielono, wspólne na żółto.

    Taki overlay ułatwia szybkie sprawdzenie, czy globalne dopasowanie jest poprawne,
    zanim przejdzie się do analizy lokalnych ROI.
    """
    h, w = canT_mask.shape
    out = np.full((h, w, 3), 255, np.uint8)

    # Maski logiczne obszarów należących do template/test
    T = canT_mask > 0
    X = alignedX_mask > 0
    both = np.logical_and(T, X)
    onlyT = np.logical_and(T, ~X)
    onlyX = np.logical_and(X, ~T)

    # Wizualizacja wnętrz (treści obrazu)
    out[onlyT] = canT_img[onlyT]
    out[onlyX] = alignedX_img[onlyX]
    out[both] = (
        0.5 * canT_img[both].astype(np.float32) +
        0.5 * alignedX_img[both].astype(np.float32)
    ).astype(np.uint8)

    # Kontury na wierzchu jako „debug” dopasowania obrysu
    edgesT = cv2.Canny(canT_mask, 50, 150) > 0
    edgesX = cv2.Canny(alignedX_mask, 50, 150) > 0

    both_e = np.logical_and(edgesT, edgesX)
    onlyT_e = np.logical_and(edgesT, ~edgesX)
    onlyX_e = np.logical_and(edgesX, ~edgesT)

    out[onlyT_e] = (0, 0, 255)      # czerwony: kontur template
    out[onlyX_e] = (0, 255, 0)      # zielony: kontur test
    out[both_e] = (0, 255, 255)     # żółty: kontury się pokrywają

    return out








def refine_bbox_by_template(imgT_gray, imgX_gray, bbox, search=3):
    """
    Lokalna korekta położenia bbox (ROI) w obrazie testowym.

    Po globalnym wyrównaniu (align) nadal mogą wystąpić drobne przesunięcia
    na poziomie pojedynczych przycisków (np. przez minimalny błąd estymacji
    transformacji, szum krawędzi, aliasing). Ta funkcja wykonuje korektę
    *tylko translacyjną* (bez skali/rotacji) poprzez dopasowanie szablonu
    (template matching).

    Parametry:
    - imgT_gray: obraz wzorca (TEMPLATE), skala szarości, po osadzeniu na kanwie
    - imgX_gray: obraz testowy (TEST), skala szarości, po globalnym wyrównaniu
    - bbox: (x, y, w, h) w układzie współrzędnych TEMPLATE
    - search: promień okna poszukiwań (piksele) wokół bboxa w obrazie testowym

    Zwraca:
    - nowy bbox (x', y', w, h) przesunięty tak, aby ROI w teście najlepiej pasował do ROI wzorca.
    """
    H, W = imgT_gray.shape[:2]
    x, y, w, h = bbox

    # --- Walidacja i "clamp" bboxa do granic obrazu ---
    # Chroni przed wyjściem poza zakres w sytuacjach granicznych (np. bbox przy krawędzi).
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))

    # ROI wzorca: to jest nasz szablon dopasowania
    roiT = imgT_gray[y:y+h, x:x+w]
    if roiT.size == 0:
        return bbox

    # --- Okno poszukiwań w obrazie testowym ---
    # Nie szukamy w całym obrazie (byłoby wolno i niestabilnie),
    # tylko lokalnie w promieniu 'search' wokół spodziewanej pozycji.
    x0 = max(0, x - search)
    y0 = max(0, y - search)
    x1 = min(W, x + w + search)
    y1 = min(H, y + h + search)

    winX = imgX_gray[y0:y1, x0:x1]
    if winX.shape[0] < h or winX.shape[1] < w:
        # Okno mniejsze niż szablon → nie da się wykonać matchTemplate
        return bbox

    # --- Dopasowanie szablonu (tylko przesunięcie) ---
    # cv2.matchTemplate zwraca mapę dopasowania; wybieramy maksimum.
    # TM_CCOEFF_NORMED daje wynik w [-1..1], odporniejszy na globalną zmianę jasności.
    res = cv2.matchTemplate(winX, roiT, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    dx, dy = max_loc  # przesunięcie w obrębie okna (winX)

    # Przeliczenie przesunięcia okna na współrzędne globalne
    new_x = x0 + dx
    new_y = y0 + dy

    return int(new_x), int(new_y), w, h




# =========================
# ANALIZA PRZYCISKÓW – detekcja konturów ROI
# =========================

def bbox_wh_from_mask(roi_mask):
    """
    Wyznacza przybliżone wymiary obiektu (pilota) na podstawie maski binarnej.

    Używane do normalizacji progów filtracji konturów (np. maksymalna szerokość
    przycisku jako ułamek szerokości pilota), aby parametry działały stabilnie
    dla różnych rozmiarów cropa/kanwy.
    """
    cnts, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        # Fallback: jeśli nie ma konturów, przyjmujemy rozmiar maski
        return roi_mask.shape[1], roi_mask.shape[0]  # fallback: cała kanwa
    cnt = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    return w, h

#=========================
# Usuwanie duplikatów konturów (problem RETR_TREE / zagnieżdżeń)
# =========================

def _bbox_center(x, y, w, h):
    """Środek bounding boxa (używany do szybkich testów zagnieżdżenia)."""
    return (x + w / 2.0, y + h / 2.0)

def _inside(cx, cy, x, y, w, h):
    """
    Sprawdza czy punkt (cx,cy) leży wewnątrz bboxa.
    Używane do wykrycia sytuacji: kontur wewnętrzny (np. napis) w konturze zewnętrznym (przycisk).
    """
    return (x <= cx <= x + w) and (y <= cy <= y + h)

def _bbox_iou(b1, b2):
    """
    IoU (Intersection over Union) dla dwóch bboxów.
    Przydatne do wykrywania konturów prawie identycznych / mocno nakładających się.
    """
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2

    xa1, ya1 = x1, y1
    xa2, ya2 = x1 + w1, y1 + h1

    xb1, yb1 = x2, y2
    xb2, yb2 = x2 + w2, y2 + h2

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def suppress_nested_by_center(contours):
    """
    Redukcja duplikatów wynikających z hierarchii konturów (np. RETR_TREE).

    Zasada:
    Jeżeli środek bbox(A) leży wewnątrz bbox(B), uznajemy że A i B reprezentują
    „ten sam obiekt” w różnych warstwach (np. kontur zewnętrzny + kontur wewnętrzny)
    i usuwamy mniejszy (według pola bboxa).

    Zwraca listę konturów po odfiltrowaniu.
    """
    if not contours:
        return contours

    boxes = [cv2.boundingRect(c) for c in contours]
    areas = [w * h for (x, y, w, h) in boxes]
    centers = [_bbox_center(*b) for b in boxes]

    keep = [True] * len(contours)

    # O(n^2) jest akceptowalne, bo liczba konturów po filtracji jest niewielka.
    for i in range(len(contours)):
        if not keep[i]:
            continue
        xi, yi, wi, hi = boxes[i]
        cxi, cyi = centers[i]
        ai = areas[i]

        for j in range(len(contours)):
            if i == j or not keep[j]:
                continue
            xj, yj, wj, hj = boxes[j]
            cjx, cjy = centers[j]
            aj = areas[j]

            # Czy jeden bbox zawiera środek drugiego?
            i_in_j = _inside(cxi, cyi, xj, yj, wj, hj)
            j_in_i = _inside(cjx, cjy, xi, yi, wi, hi)

            if i_in_j:
                # Usuń mniejszy; w remisie usuń jeden deterministycznie
                if ai < aj:
                    keep[i] = False
                    break
                elif ai > aj:
                    keep[j] = False
                else:
                    keep[j] = False

            elif j_in_i:
                if aj < ai:
                    keep[j] = False
                elif aj > ai:
                    keep[i] = False
                    break
                else:
                    keep[j] = False

    return [c for c, k in zip(contours, keep) if k]
    
    
def suppress_similar_contours(contours, iou_thr=0.6, center_eps=3.0):
    """
    Rozszerzona redukcja duplikatów konturów.

    Usuwa pary konturów, które są do siebie „zbyt podobne”, tj.:
    - są zagnieżdżone (jak w suppress_nested_by_center),
    - mają wysoki IoU bboxów (> iou_thr),
    - mają bardzo blisko położone środki (<= center_eps).

    Zostawia większy (po polu bboxa) z pary.
    Funkcja przydatna, gdy detekcja generuje kilka prawie identycznych konturów
    dla tego samego przycisku.
    """
    if not contours:
        return contours

    boxes   = [cv2.boundingRect(c) for c in contours]
    areas   = [w * h for (x, y, w, h) in boxes]
    centers = [_bbox_center(*b) for b in boxes]

    keep = [True] * len(contours)

    for i in range(len(contours)):
        if not keep[i]:
            continue

        xi, yi, wi, hi = boxes[i]
        cxi, cyi = centers[i]
        ai = areas[i]

        for j in range(i + 1, len(contours)):
            if not keep[j]:
                continue

            xj, yj, wj, hj = boxes[j]
            cjx, cjy = centers[j]
            aj = areas[j]

            i_in_j = _inside(cxi, cyi, xj, yj, wj, hj)
            j_in_i = _inside(cjx, cjy, xi, yi, wi, hi)

            iou = _bbox_iou(boxes[i], boxes[j])
            dist_centers = math.hypot(cxi - cjx, cyi - cjy)

            similar = i_in_j or j_in_i or (iou > iou_thr) or (dist_centers <= center_eps)
            if not similar:
                continue

            # Usuń mniejszy; w remisie usuń jeden deterministycznie
            if ai < aj:
                keep[i] = False
                break
            elif aj < ai:
                keep[j] = False
            else:
                keep[j] = False

    return [c for c, k in zip(contours, keep) if k]



def znajdz_kontury_przyciskow(
    img_gray,
    roi_mask,
    debug=False,
    max_w_frac=4.0/5.0,   # maks. 1/3 szerokości pilota
    max_h_frac=0.25       # maks. 0.15 wysokości pilota
):
    """
    Detekcja przycisków w torze szarości (tekstura/kontrast).

    Pipeline:
    1) wyciszenie tła poza pilotem (maskowanie),
    2) wzmocnienie kontrastu lokalnego (CLAHE),
    3) progowanie adaptacyjne (wydobycie napisów/obrysów),
    4) domknięcie morfologiczne (scalanie fragmentów konturów),
    5) ekstrakcja konturów (RETR_TREE -> potencjalne duplikaty),
    6) filtracja geometryczna: pole, proporcje, wymiary, wypełnienie,
    7) redukcja duplikatów konturów wynikających z hierarchii.

    Zwraca:
    - listę konturów kandydatów na przyciski w układzie współrzędnych kanwy.
    """
    # Tło poza obiektem ustawiamy na białe, aby progowanie nie łapało szumu z tła
    gray = img_gray.copy()
    gray[roi_mask == 0] = 255  # jasne tło poza pilotem

    # CLAHE: poprawa lokalnego kontrastu (ułatwia wydobycie obrysów i napisów)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Lekkie wygładzenie przed progowaniem (redukcja „ziarna”)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # Progowanie adaptacyjne – dobrze działa dla nierównomiernego oświetlenia
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15,
        C=7
    )

    # Dodatkowo wymuszamy detekcję tylko wewnątrz pilota
    thresh[roi_mask == 0] = 0

    # Domknięcie: scala przerwane fragmenty konturów (np. przez refleksy / tekstury)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # RETR_TREE daje pełną hierarchię (zewnętrzne + wewnętrzne kontury),
    # dlatego później konieczna jest deduplikacja.
    kontury, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # Progi pola wyrażone jako ułamek pola pilota -> normalizacja niezależna od skali
    pilot_area = float((roi_mask > 0).sum())
    max_area = 0.15 * pilot_area
    min_area = max(0.0005 * pilot_area, 10.0)

    # Progi maksymalnych wymiarów przycisku (ułamki wymiarów bboxa pilota)
    pilot_w, pilot_h = bbox_wh_from_mask(roi_mask)
    max_w_abs = max_w_frac * float(pilot_w)
    max_h_abs = max_h_frac * float(pilot_h)

    przyciski = []
    for cnt in kontury:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        # Twarde ograniczenie rozmiaru: odrzucamy elementy zbyt duże, żeby były przyciskiem
        if w > max_w_abs or h > max_h_abs:
            continue
        
        # Proporcje bboxa: odrzucenie bardzo długich/ bardzo wysokich „śmieci”
        ar = w / float(h) if h > 0 else 9999.0
        if not (0.4 < ar < 2.6):
            continue

        # Fill ratio: przycisk powinien wypełniać istotną część bboxa
        rect_area = w * h
        fill_ratio = area / rect_area if rect_area > 0 else 0
        if fill_ratio <= 0.4:
            continue

        przyciski.append(cnt)

    # Deduplikacja konturów wynikających z hierarchii (np. kontur obrysu + kontur wnętrza)
    before = len(przyciski)
    przyciski = suppress_nested_by_center(przyciski)
    after = len(przyciski)

    if debug:
        print(f"[DEBUG] nested filter (gray): {before} -> {after}")
        print(f"[DEBUG] Wszystkich konturów(gray): {len(kontury)}, wybranych przycisków: {len(przyciski)} "
              f"(max_w={max_w_abs:.1f}, max_h={max_h_abs:.1f})")

    return przyciski


def znajdz_kolorowe_przyciski(
    img_bgr,
    roi_mask,
    debug=False,
    max_w_frac=2.0/5.0,
    max_h_frac=0.15
):
    """
    Detekcja przycisków w torze kolorystycznym (HSV).

    Cel:
    Wzbogacenie detekcji o elementy o słabym kontraście w skali szarości,
    ale wyróżniające się kolorem (np. czerwone/zielone przyciski).

    Pipeline:
    1) konwersja BGR -> HSV,
    2) progowanie barwy (maski dla czerwonego i zielonego),
    3) ograniczenie do obszaru pilota (roi_mask),
    4) operacje morfologiczne (open/close) dla redukcji szumu,
    5) ekstrakcja konturów i filtracja geometryczna jak w torze szarości,
    6) deduplikacja konturów.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Czerwony w HSV jest „zawinięty” na końcach zakresu Hue, więc potrzebne są dwa przedziały
    lower_red1 = np.array([0, 70, 50], np.uint8)
    upper_red1 = np.array([10, 255, 255], np.uint8)
    lower_red2 = np.array([170, 70, 50], np.uint8)
    upper_red2 = np.array([180, 255, 255], np.uint8)

    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)

    # Zielony – pojedynczy zakres Hue
    lower_green = np.array([35, 70, 50], np.uint8)
    upper_green = np.array([85, 255, 255], np.uint8)
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    # --- Niebieski ---
    lower_blue = np.array([85, 70, 50])
    upper_blue = np.array([130, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # --- Żółty ---
    lower_yellow = np.array([20, 70, 50])
    upper_yellow = np.array([35, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # --- Pomarańczowy ---
    lower_orange = np.array([10, 70, 50])
    upper_orange = np.array([20, 255, 255])
    mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)

    # --- Fioletowy ---
    lower_purple = np.array([130, 70, 50])
    upper_purple  = np.array([170, 255, 255])
    mask_purple  = cv2.inRange(hsv, lower_purple , upper_purple )

    # --- Połączenie wszystkich kolorów ---
    mask_color = (
        mask_red |
        mask_green |
        mask_blue |
        mask_yellow |
        mask_orange |
        mask_purple 
    )

    # ograniczamy do obszaru pilota
    mask_color[roi_mask == 0] = 0

    # Morfologia: usuwa drobne wyspy i scala ubytki w masce
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_color = cv2.morphologyEx(mask_color, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_color = cv2.morphologyEx(mask_color, cv2.MORPH_CLOSE, kernel, iterations=2)

    kontury, _ = cv2.findContours(mask_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Progi jak w torze szarości (znormalizowane względem obszaru/wymiarów pilota)
    pilot_area = float((roi_mask > 0).sum())
    max_area = 0.15 * pilot_area
    min_area = max(0.0005 * pilot_area, 10.0)

    pilot_w, pilot_h = bbox_wh_from_mask(roi_mask)
    max_w_abs = max_w_frac * float(pilot_w)
    max_h_abs = max_h_frac * float(pilot_h)

    przyciski = []
    for cnt in kontury:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w > max_w_abs or h > max_h_abs:
            continue

        ar = w / float(h) if h > 0 else 9999.0
        if not (0.4 < ar < 2.6):
            continue

        rect_area = w * h
        fill_ratio = area / rect_area if rect_area > 0 else 0
        if fill_ratio <= 0.4:
            continue

        przyciski.append(cnt)

    before = len(przyciski)
    przyciski = suppress_nested_by_center(przyciski)
    after = len(przyciski)

    if debug:
        print(f"[DEBUG] nested filter (color): {before} -> {after}")
        print(f"[DEBUG] Kolorowych konturów: {len(kontury)}, wybranych przycisków: {len(przyciski)} "
              f"(max_w={max_w_abs:.1f}, max_h={max_h_abs:.1f})")

    return przyciski


def narysuj_i_opisz_przyciski(img_bgr, roi_mask, przyciski, out_path, label):
    """
    Funkcja diagnostyczna: wizualizacja wykrytych przycisków.

    - Rysuje prostokąty ograniczające (bbox) dla listy konturów,
    - zapisuje podgląd do pliku,
    - zwraca listę struktur opisujących przyciski (id, bbox, środek, pole).

    Dzięki temu można porównać liczbę i położenie wykrytych ROI
    pomiędzy wzorcem a obrazem testowym oraz łatwo analizować FP/FN detekcji.
    """
    vis = img_bgr.copy()
    # Dla czytelności ustawiamy tło poza pilotem na białe
    vis[roi_mask == 0] = (255, 255, 255)

    wynik = []

    for i, c in enumerate(przyciski, start=1):
        x, y, w, h = cv2.boundingRect(c)

        # Zielona ramka jako standardowa wizualizacja ROI
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

        area = cv2.contourArea(c)

        # Środek bboxa jest wygodny do sortowania i parowania ROI między obrazami
        cx = x + w // 2
        cy = y + h // 2
        wynik.append({
            "id": i,
            "x": x, "y": y, "w": w, "h": h,
            "cx": cx, "cy": cy,
            "area": float(area)
        })

    # Sortowanie top-down, left-right daje stabilną kolejność „czytania” przycisków
    wynik.sort(key=lambda d: (d["cy"], d["cx"]))

    # Zapis obrazu diagnostycznego
    cv2.imwrite(out_path, vis)

    print(f"\n[{label}] wykryte przyciski (łącznie): {len(wynik)}")

    return wynik

###########################################
# Sprawdzanie odpowiadających współrzędnych
# PORÓWNYWANIE ROI wg bbox z TEMPLATE
###########################################
import math

def clamp_bbox(x, y, w, h, W, H, pad=0):
    """
    Ogranicza (clamp) bbox do granic obrazu oraz opcjonalnie dodaje margines.

    Cel:
    - zabezpieczenie przed wyjściem poza zakres (częsty problem przy korektach bboxa),
    - możliwość dodania niewielkiego "bufora" (pad), aby ROI objęło cały przycisk
      nawet przy minimalnych przesunięciach po wyrównaniu.

    Parametry:
    - (x, y, w, h): bbox wejściowy
    - (W, H): wymiary obrazu (szerokość, wysokość)
    - pad: margines w pikselach (dodawany na wszystkie strony)

    Zwraca:
    - bbox w postaci int (x, y, w, h) gwarantujący dodatni rozmiar (w>=1, h>=1).
    """
    # Konwersja do współrzędnych narożnych ułatwia „podciąganie” do granic obrazu
    x2, y2 = x + w, y + h

    # Dodanie marginesu i jednoczesne ograniczenie do [0..W/H]
    x = max(0, x - pad); y = max(0, y - pad)
    x2 = min(W, x2 + pad); y2 = min(H, y2 + pad)

    # Zapewnienie dodatnich wymiarów (ważne, gdy bbox był częściowo poza obrazem)
    w = max(1, x2 - x); h = max(1, y2 - y)
    return int(x), int(y), int(w), int(h)

def roi_from_bbox(img, bbox):
    """
    Wyciąga ROI z obrazu na podstawie bboxa i zwraca kopię.

    Uwaga:
    - .copy() jest celowe, żeby dalsze operacje na ROI nie modyfikowały obrazu źródłowego
      (np. przy debugowaniu/rysowaniu).
    """
    x, y, w, h = bbox
    return img[y:y+h, x:x+w].copy()

def hsv_stats_and_label(bgr, mask=None):
    """
    Oblicza statystyki HSV w ROI i nadaje heurystyczną etykietę koloru.

    Cel:
    - szybka, interpretowalna klasyfikacja barwy (np. "szary", "niebieski", "zielony"),
    - pozwala w decyzji użyć reguły: kolor jest istotny tylko, gdy kategorie barw się różnią.

    Parametry:
    - bgr: ROI w przestrzeni BGR
    - mask: opcjonalna maska pikseli (np. żeby pominąć tło/obramowanie)

    Zwraca:
    - słownik: średnie H/S/V oraz etykieta tekstowa.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if mask is None:
        # Domyślnie analizujemy cały ROI
        mask = np.ones(hsv.shape[:2], np.uint8)*255
    
    # Wektorujemy piksele objęte maską; łatwo liczyć średnie i unikać tła
    H = hsv[:,:,0][mask>0]; S = hsv[:,:,1][mask>0]; V = hsv[:,:,2][mask>0]
    if len(H)==0:
        # Brak pikseli w masce -> brak informacji
        return {"mean_h":None, "mean_s":None, "mean_v":None, "label":"nieznany"}
    mean_h, mean_s, mean_v = float(np.mean(H)), float(np.mean(S)), float(np.mean(V))
    
    # Heurystyczne mapowanie HSV -> kategoria koloru
    # (wystarczające do sygnału "kolor się zmienił / nie zmienił")
    def lab(h,s,v):
        if v < 40: return "czarny"
        if s < 40:
            return "bialy" if v > 200 else "szary"
        if h < 10 or h >= 170: return "czerwony"
        if h < 25: return "pomaranczowy"
        if h < 35: return "zolty"
        if h < 85: return "zielony"
        if h < 100: return "turkusowy"
        if h < 130: return "niebieski"
        if h < 160: return "fioletowy"
        return "rozowy"
    label = lab(mean_h, mean_s, mean_v)
    return {"mean_h":mean_h, "mean_s":mean_s, "mean_v":mean_v, "label":label}

def hue_hist_intersection(bgrA, bgrB, bins=30):
    """
    Miara podobieństwa histogramów barwy (Hue) dla dwóch ROI.

    Idea:
    - liczymy histogram Hue dla A i B,
    - miarą podobieństwa jest suma minimów (intersection),
    - normalizacja przez sumę histA daje wynik w [0..1].

    Uwaga:
    - miara jest odporna na niewielkie różnice oświetlenia, bo bazuje na rozkładzie Hue,
      a nie na pojedynczej wartości średniej.
    """
    hsvA = cv2.cvtColor(bgrA, cv2.COLOR_BGR2HSV)
    hsvB = cv2.cvtColor(bgrB, cv2.COLOR_BGR2HSV)
    hA = hsvA[:,:,0].ravel().astype(np.float32)
    hB = hsvB[:,:,0].ravel().astype(np.float32)
    histA,_ = np.histogram(hA, bins=bins, range=(0,180))
    histB,_ = np.histogram(hB, bins=bins, range=(0,180))
    histA = histA.astype(np.float32); histB = histB.astype(np.float32)

    # Intersection histogramów – ile "wspólnej masy" rozkładu barwy
    inter = np.sum(np.minimum(histA, histB)) / (np.sum(histA)+1e-9)
    return float(inter)  # [0..1]

def norm_patch_for_match(gray, out_size=64):
    """
    Normalizacja ROI do porównań wyglądu (NCC):
    - CLAHE wzmacnia kontrast lokalny (teksty/piktogramy),
    - resize do stałego rozmiaru ujednolica metryki między różnymi bboxami.

    out_size=64 jest kompromisem: wystarczająco duże do detali, a nadal szybkie.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    g = clahe.apply(gray)
    return cv2.resize(g, (out_size, out_size), interpolation=cv2.INTER_AREA)

def ncc_similarity(patchA, patchB):
    """
    NCC (Normalized Cross-Correlation) jako miara podobieństwa wyglądu.

    Implementacja wykorzystuje TM_CCOEFF_NORMED:
    - wynik w [-1..1],
    - 1 oznacza idealne dopasowanie,
    - jest względnie odporne na globalną zmianę jasności/offset.
    """
    res = cv2.matchTemplate(patchA, patchB, cv2.TM_CCOEFF_NORMED)
    return float(res[0,0])


def ssim_simple(grayA, grayB):
    """
    Prosta (globalna) wersja SSIM dla dwóch obrazów w skali szarości.

    - Bez okienkowania (nie jest to pełny SSIM z literatury),
      ale daje stabilny wskaźnik podobieństwa strukturalnego.
    - Wartość zwykle w okolicy [-1..1], gdzie 1 oznacza bardzo podobne obrazy.

    SSIM jest wrażliwy na zmiany struktury (np. inny piktogram, inny napis).
    """
    grayA = grayA.astype(np.float64)
    grayB = grayB.astype(np.float64)

    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    muA = grayA.mean()
    muB = grayB.mean()

    sigmaA2 = ((grayA - muA) ** 2).mean()
    sigmaB2 = ((grayB - muB) ** 2).mean()
    sigmaAB = ((grayA - muA) * (grayB - muB)).mean()

    num = (2 * muA * muB + C1) * (2 * sigmaAB + C2)
    den = (muA ** 2 + muB ** 2 + C1) * (sigmaA2 + sigmaB2 + C2)
    if den == 0:
        return 1.0
    return float(num / den)


def compare_roi_pair(roiT_bgr, roiX_bgr):
    """
    Ekstrakcja metryk porównawczych dla pary ROI (TEMPLATE vs TEST).

    Funkcja:
    - liczy zestaw niezależnych metryk (kolor, wygląd, piksele, histogramy, krawędzie, cechy lokalne),
    - zwraca je w słowniku,
    - sama nie podejmuje decyzji (od tego jest verdict_from_metrics).

    Rozdzielenie "cechy" vs "decyzja" ułatwia strojenie progów i analizę błędów.
    """
    # --- KOLOR (HSV) ---
    colT = hsv_stats_and_label(roiT_bgr)
    colX = hsv_stats_and_label(roiX_bgr)

    # Miara podobieństwa rozkładu Hue (bardziej stabilna niż sama średnia barwy)
    hue_inter = hue_hist_intersection(roiT_bgr, roiX_bgr)  # [0..1]

    # --- SKALA SZAROŚCI (ORYGINALNE ROZMIARY ROI) ---
    grayT = cv2.cvtColor(roiT_bgr, cv2.COLOR_BGR2GRAY)
    grayX = cv2.cvtColor(roiX_bgr, cv2.COLOR_BGR2GRAY)

    # --- WERSJA PRZESKALOWANA 64x64 ---
    # Standaryzujemy rozmiar, aby metryki pikselowe/histogramowe były porównywalne.
    TARGET_SIZE = (64, 64)
    grayT_r = cv2.resize(grayT, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    grayX_r = cv2.resize(grayX, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    # --- WYGLĄD (NCC) ---
    # NCC liczymy na patchach po CLAHE+resize (wzmacnia tekstury i napisy).
    pT = norm_patch_for_match(grayT, 64)
    pX = norm_patch_for_match(grayX, 64)
    ncc = ncc_similarity(pT, pX)  # [-1..1]

    # --- MSE / PSNR (na 64x64) ---
    # Metryki pikselowe są wrażliwe na oświetlenie i szum, dlatego w logice decyzji są "soft".
    diff = grayT_r.astype(np.float32) - grayX_r.astype(np.float32)
    mse = float(np.mean(diff ** 2))
    if mse > 0:
        psnr = float(10 * math.log10((255.0 ** 2) / mse))
    else:
        psnr = float("inf")

    # --- SSIM (na 64x64) ---
    # SSIM jest mocny w wykrywaniu zmian struktury (piktogram/napis), często lepszy niż MSE/PSNR.
    ssim_val = ssim_simple(grayT_r, grayX_r)

    # --- HISTOGRAMY (szarość, 64x64) ---
    # Dodatkowy sygnał zgodności rozkładu intensywności (np. cień/kontrast).
    histT = cv2.calcHist([grayT_r], [0], None, [32], [0, 256])
    histX = cv2.calcHist([grayX_r], [0], None, [32], [0, 256])
    cv2.normalize(histT, histT)
    cv2.normalize(histX, histX)

    hist_corr   = float(cv2.compareHist(histT, histX, cv2.HISTCMP_CORREL))
    hist_chi2   = float(cv2.compareHist(histT, histX, cv2.HISTCMP_CHISQR))
    hist_bhatta = float(cv2.compareHist(histT, histX, cv2.HISTCMP_BHATTACHARYYA))

    # --- KSZTAŁT (matchShapes) ---
    # Liczone na oryginalnym ROI (kontury po Otsu). Metryka bywa niestabilna dla małych ROI,
    # więc w obecnej wersji służy głównie diagnostycznie (nie musi brać udziału w werdykcie).
    _, binT = cv2.threshold(grayT, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, binX = cv2.threshold(grayX, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cntsT, _ = cv2.findContours(binT, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cntsX, _ = cv2.findContours(binX, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cntsT and cntsX:
        cT = max(cntsT, key=cv2.contourArea)
        cX = max(cntsX, key=cv2.contourArea)
        shape_match = float(cv2.matchShapes(cT, cX, cv2.CONTOURS_MATCH_I3, 0.0))
    else:
        shape_match = 1e9  # brak sensownego konturu

    # --- CHAMFER DISTANCE (krawędzie, oryginalne ROI) ---
    # Chamfer jest bardzo czuły na minimalne przesunięcia krawędzi i artefakty progowania,
    # dlatego w decyzji ma mechanizm "zmiękczania" gdy NCC/SSIM są bardzo wysokie.
    edgesT = cv2.Canny(grayT, 50, 150)
    edgesX = cv2.Canny(grayX, 50, 150)

    edgesT_inv = np.where(edgesT > 0, 0, 255).astype(np.uint8)
    edgesX_inv = np.where(edgesX > 0, 0, 255).astype(np.uint8)

    distX = cv2.distanceTransform(edgesX_inv, cv2.DIST_L2, 3)
    distT = cv2.distanceTransform(edgesT_inv, cv2.DIST_L2, 3)

    if np.any(edgesT > 0):
        d1 = float(distX[edgesT > 0].mean())
    else:
        d1 = 0.0
    if np.any(edgesX > 0):
        d2 = float(distT[edgesX > 0].mean())
    else:
        d2 = 0.0

    chamfer = 0.5 * (d1 + d2)

    # --- CECHY LOKALNE ORB (oryginalne ROI) ---
    # ORB działa jako dodatkowy sygnał: gdy są dopasowania, oceniamy ich jakość.
    # Brak punktów/dopasowań nie jest karany (ważne dla "gładkich" przycisków).
    try:
        orb = cv2.ORB_create()
        kpT, desT = orb.detectAndCompute(grayT, None)
        kpX, desX = orb.detectAndCompute(grayX, None)

        if desT is not None and desX is not None and len(kpT) > 0 and len(kpX) > 0:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(desT, desX)
            matches = sorted(matches, key=lambda m: m.distance)

            num_matches = len(matches)
            max_possible = min(len(kpT), len(kpX))
            orb_ratio = float(num_matches) / max_possible if max_possible > 0 else 0.0
            orb_mean_dist = float(np.mean([m.distance for m in matches])) if matches else 0.0
        else:
            num_matches = 0
            orb_ratio = 0.0
            orb_mean_dist = 1e9
    except Exception:
        num_matches = 0
        orb_ratio = 0.0
        orb_mean_dist = 1e9

    # Zwracamy komplet metryk w jednolitej strukturze (łatwe logowanie/analiza)
    return {
        # kolor
        "labelT": colT["label"],
        "labelX": colX["label"],
        "hue_inter": hue_inter,

        # wygląd (oryginalne)
        "ncc": ncc,

        # pikselowe (64x64)
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim_val,

        # histogramowe (64x64)
        "hist_corr": hist_corr,
        "hist_chi2": hist_chi2,
        "hist_bhatta": hist_bhatta,

        # kształt w ROI (oryginał)
        "shape_match": shape_match,
        "chamfer": chamfer,

        # cechy lokalne (oryginał)
        "orb_matches": num_matches,
        "orb_ratio": orb_ratio,
        "orb_mean_dist": orb_mean_dist,

    }



def verdict_from_metrics(m, color_strict=False):
    """
    Regułowy werdykt dla pojedynczego ROI (przycisku) na podstawie metryk.

    Koncepcja:
    - „hard” (twarde) przesłanki: pojedyncza wystarczy do odrzucenia ROI,
    - „soft” (miękkie) przesłanki: pojedyncza nie dyskwalifikuje, ale ich suma może.

    Zasady agregacji:
    1) jeśli istnieje co najmniej jedna hard -> ROI = NIE OK
    2) jeśli soft >= 4 -> ROI = NIE OK
    3) w przeciwnym razie ROI = OK (z ewentualnym komentarzem diagnostycznym)

    Funkcja zwraca:
    - bool (True=OK, False=NIE OK)
    - string z powodami (do logów / analizy błędów)
    """

    reasons_all = []     # wszystko co znaleźliśmy (do logu)
    hard_reasons = []    # mocne powody
    soft_reasons = []    # delikatne powody

    def add_reason(msg, hard=True):
        # Jedno miejsce dodawania powodów => spójne logi i łatwiejsze debugowanie.
        reasons_all.append(msg)
        if hard:
            hard_reasons.append(msg)
        else:
            soft_reasons.append(msg)

    # --- PROGI (dobrane empirycznie na podstawie testów) ---

    # KOLOR (Hue intersection) – używany tylko, gdy etykiety koloru się różnią
    HUE_MIN_SOFT   = 0.70
    HUE_MIN_HARD   = 0.50

    if color_strict:
        # tryb „ostrzejszy” (np. przy bardziej kontrolowanym oświetleniu)
        HUE_MIN_SOFT = 0.75
        HUE_MIN_HARD = 0.60

    # WYGLĄD (NCC / SSIM) – główne metryki „wizualnej zgodności”
    NCC_SOFT  = 0.85
    NCC_HARD  = 0.75

    SSIM_SOFT = 0.95
    SSIM_HARD = 0.90

    # KSZTAŁT (Chamfer) – metryka bardzo czuła, dlatego ma wyjątek „zmiękczania”
    CHAMFER_SOFT = 5.0
    CHAMFER_HARD = 12.0 

    # PIKSLOWE (zawsze soft) – wrażliwe na oświetlenie/szum/odbłyski
    MSE_MAX_GOOD  = 250.0
    PSNR_MIN_GOOD = 24.0

    # HISTOGRAMY (zawsze soft) – wsparcie dla oceny jasności/kontrastu
    HISTCORR_SOFT = 0.85
    CHI2_SOFT     = 2.0
    BHATT_SOFT    = 0.55

    # ORB (soft tylko gdy dopasowania istnieją, ale są kiepskiej jakości)
    ORB_MIN_MATCHES_SOFT = 1
    ORB_MAX_DIST_SOFT    = 80.0

    # --- 1) KOLOR ---
    # Kolor ma sens tylko, gdy "kategoria" barwy się zmieniła.
    if m["labelT"] != m["labelX"]:
        if m["hue_inter"] < HUE_MIN_HARD:
            add_reason(
                f"kolor: {m['labelT']}→{m['labelX']} (H_inter={m['hue_inter']:.2f}< {HUE_MIN_HARD:.2f})",
                hard=True
            )
        elif m["hue_inter"] < HUE_MIN_SOFT:
            add_reason(
                f"kolor: {m['labelT']}→{m['labelX']} (H_inter={m['hue_inter']:.2f}< {HUE_MIN_SOFT:.2f})",
                hard=False
            )

    # --- 2) KSZTAŁT (Chamfer) ---
    if m["chamfer"] > CHAMFER_HARD:
        # Chamfer bywa zawyżony przez drobne artefakty krawędzi.
        # Jeśli NCC i SSIM są niemal idealne, traktujemy to jako soft (a nie hard).
        if (m["ncc"] > 0.96) and (m["ssim"] > 0.985):
            add_reason(
                f"Chamfer={m['chamfer']:.3f}> {CHAMFER_HARD:.2f} (ale NCC/SSIM bardzo dobre)",
                hard=False
            )
        else:
            add_reason(f"Chamfer={m['chamfer']:.3f}> {CHAMFER_HARD:.2f}", hard=True)

    elif m["chamfer"] > CHAMFER_SOFT:
        add_reason(f"Chamfer={m['chamfer']:.3f}> {CHAMFER_SOFT:.2f}", hard=False)


    # --- 3) WYGLĄD (NCC / SSIM) ---
    # NCC: korelacja wyglądu po normalizacji (mocny wskaźnik, często decydujący)
    if m["ncc"] < NCC_HARD:
        add_reason(f"NCC={m['ncc']:.2f}< {NCC_HARD:.2f}", hard=True)
    elif m["ncc"] < NCC_SOFT:
        add_reason(f"NCC={m['ncc']:.2f}< {NCC_SOFT:.2f}", hard=False)

    # SSIM: podobieństwo strukturalne (dobrze wykrywa różnice w piktogramach/tekście)
    if m["ssim"] < SSIM_HARD:
        add_reason(f"SSIM={m['ssim']:.3f}< {SSIM_HARD:.2f}", hard=True)
    elif m["ssim"] < SSIM_SOFT:
        add_reason(f"SSIM={m['ssim']:.3f}< {SSIM_SOFT:.2f}", hard=False)

    # --- 4) PIKSELE / SZUM (zawsze soft) ---
    if (m["mse"] > MSE_MAX_GOOD) or (m["psnr"] < PSNR_MIN_GOOD):
        add_reason(
            f"MSE={m['mse']:.1f}, PSNR={m['psnr']:.1f}dB (słabsza zgodność pikselowa)",
            hard=False
        )

    # --- 5) HISTOGRAMY (zawsze soft) ---
    if m["hist_corr"] < HISTCORR_SOFT:
        add_reason(f"HistCorr={m['hist_corr']:.3f}< {HISTCORR_SOFT:.2f}", hard=False)

    if m["hist_chi2"] > CHI2_SOFT:
        add_reason(f"Chi2={m['hist_chi2']:.3f}> {CHI2_SOFT:.2f}", hard=False)

    if m["hist_bhatta"] > BHATT_SOFT:
        add_reason(f"Bhatt={m['hist_bhatta']:.3f}> {BHATT_SOFT:.2f}", hard=False)

    # --- 6) ORB (soft tylko gdy są dopasowania, ale są słabe) ---
    # Brak dopasowań ORB nie jest karany, bo wiele przycisków może mieć mało tekstury.
    if m["orb_matches"] > 0:
        if (m["orb_matches"] < ORB_MIN_MATCHES_SOFT) or (m["orb_mean_dist"] > ORB_MAX_DIST_SOFT):
            add_reason(
                f"ORB: matches={m['orb_matches']}, meanDist={m['orb_mean_dist']:.1f}",
                hard=False
            )

    # --- FINALNA DECYZJA ---
    if len(hard_reasons) > 0:
        # Jeden hard => odrzucamy ROI
        return False, "; ".join(reasons_all)

    if len(soft_reasons) >= 4:
        # Wiele soft => kumulacja drobnych odchyleń traktowana jako realna niezgodność
        return False, "; ".join(reasons_all)

    # OK: albo bez powodów, albo z diagnostyką (soft) do strojenia progów
    if len(reasons_all) == 0:
        return True, "OK"
    else:
        return True, "; ".join(reasons_all)



def draw_rois_used(img_bgr, roi_mask, rois, out_path, title="ROI"):
    """
    Wizualizacja ROI użytych w porównaniu (debug/raport).

    Parametry:
    - img_bgr: obraz (po wyrównaniu) w BGR
    - roi_mask: maska pilota (po wyrównaniu) – do wybielenia tła
    - rois: lista słowników, np.:
        [{"id":1,"x":..,"y":..,"w":..,"h":..,"ok":True/False}, ...]
      gdzie 'ok' może być:
        True  -> ROI uznane za zgodne,
        False -> ROI uznane za niezgodne,
        None/brak -> ROI bez oceny (np. tylko podgląd).
    - out_path: ścieżka zapisu obrazu wynikowego
    - title: prefiks etykiet wypisywanych na obrazie

    Wynik:
    - zapisuje plik graficzny z narysowanymi bboxami i opisami.
    """
    vis = img_bgr.copy()

    # Dla czytelności: tło poza pilotem jest białe (łatwiej ocenić ROI na raporcie)
    vis[roi_mask == 0] = (255, 255, 255)

    for r in rois:
        bid = int(r["id"])
        x, y, w, h = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
        ok = r.get("ok", None)

        # Kolor ramki zależny od werdyktu:
        # - zielony: OK,
        # - czerwony: NOK,
        # - niebieski: brak werdyktu / neutralnie.
        if ok is True:
            color = (0, 255, 0)
        elif ok is False:
            color = (0, 0, 255)
        else:
            color = (255, 0, 0)

        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        cv2.putText(vis, f"{title} #{bid}", (x, max(0, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # Zapis obrazu diagnostycznego do analizy FP/FN i strojenia progów
    cv2.imwrite(out_path, vis)




def run_comparison(template_path, test_path, OUTDIR_DEBUG, DEBUG):
    """
    Uruchamia pełny pipeline porównania:
    1) segmentacja i wstępne „wyprostowanie” obu obrazów (template/test),
    2) osadzenie na wspólnej kanwie (ułatwia wyrównanie),
    3) estymacja transformacji sztywnej test->template (obrót + przesunięcie),
    4) walidacja globalnego kształtu (IoU, matchShapes, Hausdorff) – filtr wstępny,
    5) detekcja przycisków oraz utworzenie listy ROI (union),
    6) porównanie ROI z lokalną korektą bboxa (matchTemplate w małym oknie),
    7) agregacja wyników (score) i decyzja globalna.

    Zwraca:
    - full_ok (bool): True tylko gdy
      (a) globalny kształt pilota jest OK oraz
      (b) wszystkie ROI są OK (score == 1.0).
    """
    # --- 1) Segmentacja korpusu pilota + wstępne ustawienie pionowe (dla obu obrazów) ---
    maskT_crop, imgT_crop = get_pilot_mask_and_img(template_path)
    maskX_crop, imgX_crop = get_pilot_mask_and_img(test_path)

    # --- 2) Wspólna kanwa ---
    # Oba obiekty umieszczamy na tej samej kanwie (z marginesem),
    # aby wyrównanie (transformacja) odbywało się w jednym układzie współrzędnych.
    H = max(maskT_crop.shape[0], maskX_crop.shape[0]) + 40
    W = max(maskT_crop.shape[1], maskX_crop.shape[1]) + 40

    canT_mask, canT_img = center_on_canvas(maskT_crop, imgT_crop, (H, W))
    canX_mask, canX_img = center_on_canvas(maskX_crop, imgX_crop, (H, W))

    # --- 3) Estymacja transformacji sztywnej (obrót + przesunięcie) na konturach ---
    # ICP na punktach krawędzi maski (test dopasowywany do template).
    M = estimate_transform(canX_mask, canT_mask)
    if M is not None:
        alignedX_mask, alignedX_img = apply_transform(canX_mask, canX_img, M, (H, W))
    else:
        # Awaryjnie: brak wyrównania (np. brak krawędzi); nadal można próbować,
        # ale kolejne etapy mogą mieć gorszą skuteczność.
        alignedX_mask, alignedX_img = canX_mask, canX_img

    # --- 4) Zapis pomocniczy masek po wyrównaniu (debug/raport) ---
    cv2.imwrite(os.path.join(OUTDIR_DEBUG, "template_mask.png"), canT_mask)
    cv2.imwrite(os.path.join(OUTDIR_DEBUG, "test_mask_aligned.png"), alignedX_mask)

    # --- 5) Metryki globalne na maskach zewnętrznych ---
    # Służą jako filtr: jeśli obiekt nie jest pilotem lub jest odwrócony / źle ujęty,
    # nie ma sensu analizować przycisków.
    cntsT, _ = cv2.findContours(canT_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cntsX, _ = cv2.findContours(alignedX_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cntT = max(cntsT, key=cv2.contourArea) if cntsT else None
    cntX = max(cntsX, key=cv2.contourArea) if cntsX else None

    j = iou(canT_mask, alignedX_mask)
    ms = cv2.matchShapes(cntT, cntX, cv2.CONTOURS_MATCH_I3, 0.0) if (cntT is not None and cntX is not None) else 1e9

    # Hausdorff liczony na punktach krawędzi maski (miara „najgorszego dopasowania”)
    try:
        hd = hausdorff(canT_mask, alignedX_mask)
    except Exception:
        hd = 1e9

    # Progi TAU_* to globalne kryteria poprawności zewnętrznego obrysu
    outer_ok = (j >= TAU_IOU_OK and ms <= TAU_MATCH_OK and hd <= TAU_HD_OK)
    verdict = "OK" if outer_ok else "NIE OK"
    print(f"IoU={j:.3f} | matchShapes={ms:.4f} | Hausdorff~={hd:.1f} -> {verdict}")


    # --- 6) Overlay do wizualnej inspekcji dopasowania (wnętrza + kontury) ---
    overlay_full = make_full_overlay(canT_img, canT_mask, alignedX_img, alignedX_mask)
    cv2.imwrite(os.path.join(OUTDIR_DEBUG, "comparison_overlay_full.png"), overlay_full)
        
    # Szarości używane później do lokalnej korekty bboxów (matchTemplate)
    grayT_full = cv2.cvtColor(canT_img, cv2.COLOR_BGR2GRAY)
    grayX_full = cv2.cvtColor(alignedX_img, cv2.COLOR_BGR2GRAY)

    # --- 7) Detekcja przycisków ---
    # Uwaga projektowa:
    # Przyciski wykrywamy na obrazach NIE-wyrównanych (canT_img i canX_img),
    # aby template i test przechodziły identyczny pipeline detekcji (symetria).
    grayT = cv2.cvtColor(canT_img, cv2.COLOR_BGR2GRAY)
    grayX = cv2.cvtColor(canX_img, cv2.COLOR_BGR2GRAY)

    # Tor 2 – analiza barwna (HSV) dla przycisków kolorowych
    przyciski_T_gray = znajdz_kontury_przyciskow(grayT, canT_mask, debug=DEBUG)
    przyciski_X_gray = znajdz_kontury_przyciskow(grayX, canX_mask, debug=DEBUG)

    # tor 2 – kolor (czerwony + zielony)
    przyciski_T_color = znajdz_kolorowe_przyciski(canT_img, canT_mask, debug=DEBUG)
    przyciski_X_color = znajdz_kolorowe_przyciski(canX_img, canX_mask, debug=DEBUG)

    # Fuzja wyników z obu torów + supresja duplikatów (IoU/środki/containment)
    przyciski_T = suppress_similar_contours(przyciski_T_gray + przyciski_T_color)
    przyciski_X = suppress_similar_contours(przyciski_X_gray + przyciski_X_color)
        
    # Dodatkowo: detekcja przycisków na teście PO WYRÓWNANIU (alignedX),
    # co poprawia spójność układu współrzędnych w porównaniu ROI.
    grayX_al = cv2.cvtColor(alignedX_img, cv2.COLOR_BGR2GRAY)
    przyciski_X_al_gray  = znajdz_kontury_przyciskow(grayX_al, alignedX_mask, debug=DEBUG)
    przyciski_X_al_color = znajdz_kolorowe_przyciski(alignedX_img, alignedX_mask, debug=DEBUG)
    przyciski_X_al = suppress_similar_contours(przyciski_X_al_gray + przyciski_X_al_color)

    # Wizualizacja + lista bboxów (posortowana po y,x dla stabilnej numeracji)
    bbox_X_al = narysuj_i_opisz_przyciski(
        alignedX_img, alignedX_mask, przyciski_X_al,
        os.path.join(OUTDIR_DEBUG, "test_buttons_aligned.png"),
        "TEST_ALIGNED"
    )

    # zapis obrazów z przyciskami + zwrócone listy bboxów (słowniki)
    bbox_T = narysuj_i_opisz_przyciski(
        canT_img, canT_mask, przyciski_T,
        os.path.join(OUTDIR_DEBUG, "template_buttons.png"),
        "TEMPLATE"
    )
    bbox_X = narysuj_i_opisz_przyciski(
        canX_img, canX_mask, przyciski_X,
        os.path.join(OUTDIR_DEBUG, "test_buttons.png"),
        "TEST"
    )

    # --- 8) Porównanie ROI ---
    # Dla każdego ROI (finalnie: union_bbox) porównujemy:
    # - ROI z template (współrzędne w układzie template),
    # - ROI z testu wyrównanego (alignedX) z lokalną korektą przesunięcia.
    H, W = canT_img.shape[:2]
    PAD = 2  # margines do bboxa (zabezpiecza przed minimalnym niedokadrowaniem)


    ok_count = 0
    nieok_count = 0
        
    rois_used_T = [] # do rysowania „jakie ROI faktycznie porównywaliśmy”
    rois_used_X = []
    
    # === UNION ROI: TEMPLATE + TEST_ALIGNED ===
    # W praktyce detekcja może dać minimalnie inną liczbę bboxów,
    # więc budujemy union i redukujemy duplikaty, aby porównywać stabilny zestaw ROI.
    def bbox_list_to_contours(bboxes):
        # Zamiana bbox -> kontur prostokąta, żeby użyć istniejącej supresji konturów
        out = []
        for b in bboxes:
            x, y, w, h = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])
            cnt = np.array([[[x, y]], [[x+w, y]], [[x+w, y+h]], [[x, y+h]]], dtype=np.int32)
            out.append(cnt)
        return out

    def contours_to_bbox_list(contours):
        # Zamiana konturów z supresji z powrotem na bboxy
        out = []
        for i, c in enumerate(contours, start=1):
            x, y, w, h = cv2.boundingRect(c)
            out.append({"id": i, "x": x, "y": y, "w": w, "h": h})
        return out

    union_raw = bbox_T + bbox_X_al
    union_cnts = suppress_similar_contours(bbox_list_to_contours(union_raw))
    union_bbox = contours_to_bbox_list(union_cnts)

    # Sortowanie stabilizuje numerację ROI w logach (ważne do debugowania)
    union_bbox.sort(key=lambda d: (d["y"] + d["h"]//2, d["x"] + d["w"]//2))

    # --- Filtr rozmiaru: ROI nie może być absurdalnie duże względem pilota ---
    # (ochrona przed konturami „tła” lub artefaktami progowania)
    pilot_w, pilot_h = bbox_wh_from_mask(canT_mask)  
    max_w_abs = 0.50 * float(pilot_w)
    max_h_abs = 0.50 * float(pilot_h)

    before = len(union_bbox)
    union_bbox = [b for b in union_bbox if (b["w"] <= max_w_abs and b["h"] <= max_h_abs)]
    after = len(union_bbox)
    total_buttons = len(union_bbox)

    if DEBUG:
        print(f"[DEBUG] size filter union_bbox: {before} -> {after} (max_w={max_w_abs:.1f}, max_h={max_h_abs:.1f})")

    print("\n=== PORÓWNANIE ROIs (wg bbox z TEMPLATE + lokalna korekta) ===")
    for b in union_bbox:
        x = int(b["x"]); y = int(b["y"]); w = int(b["w"]); h = int(b["h"])
        bx, by, bw, bh = clamp_bbox(x, y, w, h, W, H, pad=PAD)

        # 1) Lokalna korekta bboxa w TEŚCIE (alignedX)
        # Cel: kompensacja mikroprzesunięć w obrębie przycisku, których nie „złapało”
        # globalne wyrównanie (M). Używamy dopasowania szablonu w oknie search.
        bx_ref, by_ref, bw_ref, bh_ref = refine_bbox_by_template(
            grayT_full, grayX_full, (bx, by, bw, bh), search=7
        )

        # --- Zapis wycinków ROI (przydatne do analizy false positive/false negative) ---
        roiT = roi_from_bbox(canT_img, (bx,     by,     bw,     bh    ))
        roiX = roi_from_bbox(alignedX_img, (bx_ref, by_ref, bw_ref, bh_ref))

        # 3) Metryki + werdykt regułowy (hard/soft)
        m = compare_roi_pair(roiT, roiX)
        ok, why = verdict_from_metrics(m, color_strict=False)
        if ok:
            ok_count += 1
        else:
            nieok_count += 1

        # === ZAPIS ROI DO PODFOLDERÓW ===
        roi_dir_T = os.path.join(OUTDIR_DEBUG, "rois", "template")
        roi_dir_X = os.path.join(OUTDIR_DEBUG, "rois", "test")
        os.makedirs(roi_dir_T, exist_ok=True)
        os.makedirs(roi_dir_X, exist_ok=True)

        bid = b["id"]
        
        # Zapamiętanie ROI użytych realnie w porównaniu (do późniejszego rysunku)
        rois_used_T.append({
            "id": bid,
            "x": bx, "y": by, "w": bw, "h": bh,
            "ok": bool(ok)
        })

        rois_used_X.append({
            "id": bid,
            "x": bx_ref, "y": by_ref, "w": bw_ref, "h": bh_ref,
            "ok": bool(ok)
        })

        fnT = os.path.join(roi_dir_T, f"roi_T_{bid:03d}.png")
        fnX = os.path.join(roi_dir_X, f"roi_X_{bid:03d}.png")
        cv2.imwrite(fnT, roiT)
        cv2.imwrite(fnX, roiX)

        # Log diagnostyczny: komplet metryk + lista powodów (hard/soft)
        verdict_str = "OK" if ok else "NIE OK"
        print(
            f"#{b['id']:02d} @ ({x},{y},{w},{h}) -> "
            f"bboxX_ref=({bx_ref},{by_ref},{bw_ref},{bh_ref}) | "
            f"kolor: {m['labelT']}→{m['labelX']} H={m['hue_inter']:.2f} | "
            f"NCC={m['ncc']:.2f} MSE={m['mse']:.2f} PSNR={m['psnr']:.2f}dB SSIM={m['ssim']:.3f} | "
            f"HistC={m['hist_corr']:.3f} Chi2={m['hist_chi2']:.3f} Bhatt={m['hist_bhatta']:.3f} | "
            f"mSh={m['shape_match']:.3f} Chamf={m['chamfer']:.3f} | "
            f"ORB: n={m['orb_matches']} r={m['orb_ratio']:.2f} d={m['orb_mean_dist']:.1f} | "
            f"WERDYKT: {verdict_str} [{why}]"
        )
        
    # --- Wizualizacja ROI faktycznie porównywanych (template i aligned test) ---
    draw_rois_used(
        canT_img, canT_mask, rois_used_T,
        os.path.join(OUTDIR_DEBUG, "template_rois_used.png"),
        title="T"
    )

    draw_rois_used(
        alignedX_img, alignedX_mask, rois_used_X,
        os.path.join(OUTDIR_DEBUG, "test_rois_used_aligned.png"),
        title="X"
    )

    # Opcjonalnie: obraz "side-by-side" dla łatwego porównania
    img_left  = cv2.imread(os.path.join(OUTDIR_DEBUG, "template_rois_used.png"))
    img_right = cv2.imread(os.path.join(OUTDIR_DEBUG, "test_rois_used_aligned.png"))
    if img_left is not None and img_right is not None and img_left.shape[0] == img_right.shape[0]:
        side = np.hstack([img_left, img_right])
        cv2.imwrite(os.path.join(OUTDIR_DEBUG, "rois_used_side_by_side.png"), side)

    # 9) PODSUMOWANIE PILOTA
    if total_buttons > 0:
        score = ok_count / total_buttons
    else:
        score = 0.0

    print("\n=== PODSUMOWANIE PILOTA ===")
    print(f"Przycisków łącznie: {total_buttons}")
    print(f"OK:      {ok_count}")
    print(f"NIE OK:  {nieok_count}")
    print(f"Score pilota: {score * 100:.1f}% przycisków OK")

    # Globalny werdykt opisowy (u Ciebie i tak LED ma logikę ostrą: tylko 100% = OK)
    if score == 1.0:
        global_verdict = "PILOT OK (wszystkie przyciski OK)"
    elif score >= 0.95:
        global_verdict = "PILOT PRAWIE OK (>=95% przycisków OK)"
    else:
        global_verdict = "PILOT NIE OK (za dużo różnic w przyciskach)"

    print(f"Globalny werdykt: {global_verdict}")

    # Warunek „pełnego OK” do LED:
    # - obrys zewnętrzny musi przejść testy globalne
    # - wszystkie przyciski muszą być OK (100%)
    full_ok = bool(outer_ok) and (score == 1.0)
    return full_ok




def main():
    """
    Program sterujący stanowiskiem na Raspberry Pi.

    Założenia interfejsu:
    - użytkownik obsługuje system wyłącznie przez klawiaturę membranową 4x4,
    - klawisz "1" wykonuje zdjęcie wzorca (template) i zapisuje je na dysk,
    - klawisz "2" wykonuje zdjęcie testowe i uruchamia analizę,
    - wynik jest sygnalizowany dwiema diodami LED (zielona=OK, czerwona=NOK).

    Tryb pracy:
    - program działa w pętli (można wielokrotnie testować obiekty),
    - wzorzec można w każdej chwili nadpisać (ponowne "1").
    """
    # Katalog na zdjęcia przechwycone z kamery (template/test)
    OUTDIR = "captures"
    TEMPLATE_PATH = os.path.join(OUTDIR, "template.jpg")
    TEST_PATH     = os.path.join(OUTDIR, "test.jpg")

    # Katalog na debug (maski, overlay, ROI, wizualizacje bboxów)
    out_debug = "out_debug"
    OUTDIR_DEBUG = out_debug
    DEBUG = True
    os.makedirs(out_debug, exist_ok=True)
    os.makedirs(OUTDIR, exist_ok=True)

    # --- Inicjalizacja kamery (Picamera2) ---
    # Konfiguracja "still" (pojedyncze zdjęcia) jest wystarczająca do inspekcji.
    picam2 = Picamera2()
    config = picam2.create_still_configuration()
    picam2.configure(config)
    picam2.start()
    time.sleep(0.5)

    # --- LEDy (sygnalizacja wyniku) ---
    # Uwaga: numeracja BCM, nie fizyczna.
    LED_RED = 18    # pin fizyczny 12 (czerwona)
    LED_GREEN = 26  # pin fizyczny 37 (zielona)


    # --- Klawiatura 4x4: mapowanie wierszy i kolumn ---
    # Klawiatura jest skanowana matrycowo: wiersze jako wyjścia, kolumny jako wejścia z pull-up.
    P1, P2, P3, P4 = 17, 27, 22, 23
    P5, P6, P7, P8 = 24, 25, 5, 6
    ROWS = [P1, P2, P3, P4]
    COLS = [P5, P6, P7, P8]

    # Oryginalny układ znaków klawiatury
    KEYS = [
        ["1","2","3","A"],
        ["4","5","6","B"],
        ["7","8","9","C"],
        ["*","0","#","D"]
    ]

    # FIX: mapa korekcyjna (praktyczna korekta wynikająca z fizycznego okablowania
    # lub konkretnego modelu klawiatury, gdzie odczyt bywa "obrócony"/przemapowany).
    FIX = {
        "D":"1", "C":"2", "B":"3", "A":"A",
        "#":"4", "9":"5", "6":"6", "3":"B",
        "0":"7", "8":"8", "5":"9", "2":"C",
        "*":"*", "7":"0", "4":"#", "1":"D"
    }

    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)

    # --- Inicjalizacja wyjść LED ---
    GPIO.setup(LED_RED, GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(LED_GREEN, GPIO.OUT, initial=GPIO.LOW)

    def leds_off():
        """Gasi obie diody (stan neutralny)."""
        GPIO.output(LED_RED, GPIO.LOW)
        GPIO.output(LED_GREEN, GPIO.LOW)

    def led_ok():
        """Sygnalizacja wyniku OK: zielona ON, czerwona OFF."""
        GPIO.output(LED_RED, GPIO.LOW)
        GPIO.output(LED_GREEN, GPIO.HIGH)

    def led_nok():
        """Sygnalizacja wyniku NOK/błędu: czerwona ON, zielona OFF."""
        GPIO.output(LED_GREEN, GPIO.LOW)
        GPIO.output(LED_RED, GPIO.HIGH)

    # --- Konfiguracja GPIO dla klawiatury ---
    # Kolumny jako wejścia z podciąganiem (pull-up), aby w spoczynku był stan HIGH.
    for c in COLS:
        GPIO.setup(c, GPIO.IN, pull_up_down=GPIO.PUD_UP)

    # Wiersze jako wyjścia: domyślnie HIGH, a podczas skanowania ustawiane chwilowo na LOW.
    for r in ROWS:
        GPIO.setup(r, GPIO.OUT)
        GPIO.output(r, GPIO.HIGH)

    def scan_key():
        """
        Skanuje matrycę klawiatury.

        Zasada:
        - dla każdego wiersza ustawiamy LOW,
        - sprawdzamy, czy któraś kolumna została „zwarcia” do LOW (wciśnięty klawisz),
        - jeśli tak, zwracamy znak z macierzy KEYS.

        Funkcja zwraca:
        - znak klawisza lub None, gdy nic nie wciśnięto.
        """
        for i, r in enumerate(ROWS):
            GPIO.output(r, GPIO.LOW)
            time.sleep(0.001) # minimalna zwłoka na stabilizację
            for j, c in enumerate(COLS):
                if GPIO.input(c) == GPIO.LOW:
                    GPIO.output(r, GPIO.HIGH)
                    return KEYS[i][j]
            GPIO.output(r, GPIO.HIGH)
        return None

    def event_loop():
        """
        Pętla obsługi stanowiska (tryb ciągły):

        - "1": wykonaj/nadpisz zdjęcie wzorca (template),
        - "2": wykonaj zdjęcie testowe i uruchom analizę (tylko jeśli istnieje template),
        - "#": usuń zdjęcie testowe (opcjonalnie),
        - "D": wyjście z programu.

        Uwaga:
        - po ustawieniu nowego template test jest unieważniany (wymuszenie świeżego testu),
        - LED świeci zgodnie z wynikiem ostatniej analizy.
        """
        have_template = os.path.exists(TEMPLATE_PATH)

        print("TRYB CIĄGŁY:")
        print("  1 = ustaw wzorzec (template) (nadpisuje)")
        print("  2 = zrób test i PORÓWNAJ do aktualnego wzorca")
        print("  # = usuń test (opcjonalnie)")
        print("  D = wyjście")
        if have_template:
            print(f"  (wzorzec już jest: {TEMPLATE_PATH})")
        else:
            print("  (brak wzorca — kliknij 1)")

        # last: prosta eliminacja powtórzeń przy trzymaniu klawisza (debounce logiczny)
        last = None

        while True:
            k = scan_key()
            if k:
                # Korekta znaku z powodu specyfiki połączeń klawiatury
                k = FIX.get(k, k)

            # Reakcja tylko na zmianę (kliknięcie), nie na trzymanie
            if k and k != last:
                if k == "1":
                    # Nowy wzorzec: diody gasimy, robimy zdjęcie, zapisujemy.
                    leds_off()
                    picam2.capture_file(TEMPLATE_PATH)
                    print(f"[OK] Zapisano WZORZEC: {TEMPLATE_PATH}")
                    have_template = True

                    # Unieważnienie testu po zmianie wzorca (czytelna logika pracy stanowiska)
                    if os.path.exists(TEST_PATH):
                        os.remove(TEST_PATH)
                    print("[INFO] Wzorzec ustawiony. Teraz kliknij 2 aby zrobić test i porównać.")

                elif k == "2":
                    # Test można wykonać dopiero po ustawieniu wzorca.
                    if not have_template:
                        print("[WARN] Najpierw ustaw wzorzec (kliknij 1).")
                    else:
                        leds_off()
                        picam2.capture_file(TEST_PATH)
                        print(f"[OK] Zapisano TEST: {TEST_PATH}")
                        print("[INFO] Uruchamiam porównanie...")

                        # Analiza obrazu: wynik -> LED
                        try:
                            full_ok = run_comparison(TEMPLATE_PATH, TEST_PATH, OUTDIR_DEBUG, DEBUG)
                            if full_ok:
                                led_ok()
                                print("[LED] OK -> zielona")
                            else:
                                led_nok()
                                print("[LED] NIE OK -> czerwona")
                        except Exception as e:
                            # Awaria pipeline traktowana jako NOK (bezpieczne zachowanie w kontroli jakości)
                            print(f"[ERROR] Analiza się wysypała: {e}")
                            led_nok()
                            print("[LED] BŁĄD -> czerwona")


                        print("[INFO] Gotowe. Możesz naciskać 2 ponownie (nowy test), albo 1 żeby zmienić wzorzec.")

                elif k == "#":
                    # Funkcja pomocnicza: usuwa test z dysku (nie wpływa na template).
                    if os.path.exists(TEST_PATH):
                        os.remove(TEST_PATH)
                        print("[OK] Usunięto test.")
                    else:
                        print("[INFO] Test nie istnieje.")

                elif k == "D":
                    # Kontrolowane zakończenie programu
                    raise SystemExit("Wyjście użytkownika.")

                last = k

            # Gdy nic nie wciśnięto, resetujemy last (żeby kolejne kliknięcie zadziałało)
            if not k:
                last = None

            time.sleep(0.05) # ograniczenie użycia CPU + prosty debounce czasowy


    try:
        event_loop()
    
    finally:
        # Sprzątanie zasobów sprzętowych (kamera + GPIO), żeby nie zostawiać pinów w stanie nieokreślonym
        try:
            picam2.stop()
        except Exception:
            pass
        GPIO.cleanup()


if __name__ == "__main__":
    main()
