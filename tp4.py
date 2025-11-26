import cv2
import numpy as np
import matplotlib.pyplot as plt

# Configuration de l'affichage avec matplotlib
plt.rcParams['figure.figsize'] = [12, 8]

# 1. GRADIENTS (Opérateur de Sobel)

# 4. Import des bibliothèques nécessaires
print("=== PARTIE 1: GRADIENTS DE SOBEL ===")

# Chargement de l'image
I = cv2.imread('catty.jpg', cv2.IMREAD_GRAYSCALE)
if I is None:
    print("Erreur: Impossible de charger l'image 'catty.jpg'")
    exit()

# 5. Définition des filtres Sobel
Gx = np.array([[-1, 0, 1],
               [-2, 0, 2],
               [-1, 0, 1]], dtype=np.float32)

Gy = np.array([[-1, -2, -1],
               [0, 0, 0],
               [1, 2, 1]], dtype=np.float32)

# 6. Application des filtres Gx et Gy
Gx_image = cv2.filter2D(I, cv2.CV_32F, Gx)
Gy_image = cv2.filter2D(I, cv2.CV_32F, Gy)

# 7. Calcul de la magnitude du gradient
G_magnitude = np.sqrt(Gx_image**2 + Gy_image**2)

# 8. Normalisation et affichage
G_magnitude_normalized = cv2.normalize(G_magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

# Affichage des résultats
plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.imshow(I, cmap='gray')
plt.title('Image Originale')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(Gx_image, cmap='gray')
plt.title('Gradient Horizontal (Gx)')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(Gy_image, cmap='gray')
plt.title('Gradient Vertical (Gy)')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(G_magnitude_normalized, cmap='gray')
plt.title('Magnitude du Gradient (G)')
plt.axis('off')

plt.tight_layout()
plt.show()

# 2. FILTRE LAPLACIEN
print("\n=== PARTIE 2: FILTRE LAPLACIEN ===")

# 1. Définition et application du masque Laplacien
L = np.array([[0, -1, 0],
              [-1, 4, -1],
              [0, -1, 0]], dtype=np.float32)

# Application du Laplacien
laplacian_image = cv2.filter2D(I, cv2.CV_32F, L)

# 2. Normalisation et visualisation
laplacian_normalized = cv2.normalize(laplacian_image, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(I, cmap='gray')
plt.title('Image Originale')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(laplacian_normalized, cmap='gray')
plt.title('Laplacien Direct')
plt.axis('off')

print("Observation: Le Laplacien détecte les zones de changement rapide d'intensité")
print("Il est sensible au bruit et détecte à la fois les contours et le bruit")

# 3. Application d'un filtre gaussien + Laplacien
# Filtre gaussien pour réduire le bruit
I_gaussian = cv2.GaussianBlur(I, (5, 5), 1.0)

# Application du Laplacien sur l'image filtrée
laplacian_gaussian = cv2.filter2D(I_gaussian, cv2.CV_32F, L)
laplacian_gaussian_normalized = cv2.normalize(laplacian_gaussian, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

plt.subplot(1, 3, 3)
plt.imshow(laplacian_gaussian_normalized, cmap='gray')
plt.title('Gaussien + Laplacien')
plt.axis('off')

plt.tight_layout()
plt.show()

# 4. Laplacien prédéfini d'OpenCV
laplacian_opencv = cv2.Laplacian(I, cv2.CV_32F)
laplacian_opencv_normalized = cv2.normalize(laplacian_opencv, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(I, cmap='gray')
plt.title('Image Originale')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(laplacian_normalized, cmap='gray')
plt.title('Laplacien Manuel')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(laplacian_opencv_normalized, cmap='gray')
plt.title('Laplacien OpenCV')
plt.axis('off')

plt.tight_layout()
plt.show()

# 3. DÉTECTEUR DE CANNY
print("\n=== PARTIE 3: DÉTECTEUR DE CANNY ===")

# Application du détecteur de Canny avec les paramètres donnés
canny_edges = cv2.Canny(I, threshold1=50, threshold2=100)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(I, cmap='gray')
plt.title('Image Originale')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(canny_edges, cmap='gray')
plt.title('Canny (50, 100)')
plt.axis('off')

# est avec différents couples de seuils
# Différentes combinaisons de seuils
thresholds = [(30, 70), (80, 160), (100, 200)]

plt.subplot(1, 3, 3)
for i, (th1, th2) in enumerate(thresholds):
    canny_variant = cv2.Canny(I, th1, th2)
    plt.figure(figsize=(15, 4))
    
    plt.subplot(1, 4, 1)
    plt.imshow(I, cmap='gray')
    plt.title('Originale')
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.imshow(canny_edges, cmap='gray')
    plt.title(f'Canny (50, 100)')
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    plt.imshow(canny_variant, cmap='gray')
    plt.title(f'Canny ({th1}, {th2})')
    plt.axis('off')
    
    # Comparaison avec les autres méthodes
    plt.subplot(1, 4, 4)
    plt.imshow(G_magnitude_normalized, cmap='gray')
    plt.title('Sobel (Magnitude)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"\nCanny avec thresholds ({th1}, {th2}):")
    print(f"- Plus de détails avec des seuils bas")
    print(f"- Moins de bruit avec des seuils élevés")

# 5. Comparaison complète des méthodes
print("\n=== COMPARAISON DES MÉTHODES ===")

plt.figure(figsize=(16, 12))

# Image originale
plt.subplot(2, 3, 1)
plt.imshow(I, cmap='gray')
plt.title('Image Originale')
plt.axis('off')

# Sobel
plt.subplot(2, 3, 2)
plt.imshow(G_magnitude_normalized, cmap='gray')
plt.title('Sobel (Magnitude)')
plt.axis('off')

# Laplacien
plt.subplot(2, 3, 3)
plt.imshow(laplacian_normalized, cmap='gray')
plt.title('Laplacien')
plt.axis('off')

# Laplacien + Gaussien
plt.subplot(2, 3, 4)
plt.imshow(laplacian_gaussian_normalized, cmap='gray')
plt.title('Laplacien + Gaussien')
plt.axis('off')

# Canny
plt.subplot(2, 3, 5)
plt.imshow(canny_edges, cmap='gray')
plt.title('Canny (50, 100)')
plt.axis('off')

# Canny avec autre seuil
canny_high = cv2.Canny(I, 100, 200)
plt.subplot(2, 3, 6)
plt.imshow(canny_high, cmap='gray')
plt.title('Canny (100, 200)')
plt.axis('off')

plt.tight_layout()
plt.show()
