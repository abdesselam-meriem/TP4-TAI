# Edge Detection Code

## What the code does:
- Detects edges in an image using 3 different methods
- Shows comparison results with visual plots

## Methods used:
1. **Sobel Operator** 
    - Gradient-based edge detection
    - Uses horizontal (Gx) and vertical (Gy) filters
    - Calculates gradient magnitude: √(Gx² + Gy²)
2. **Laplacian Filter**  
    - Second-derivative based detection
    - Uses kernel: [[0,-1,0], [-1,4,-1], [0,-1,0]]
    - Also tested with Gaussian blur preprocessing
3. **Canny Detector** 
- Multi-stage algorithm:
    1. Noise reduction (Gaussian blur)
    2. Gradient calculation
    3. Non-maximum suppression
    4. Hysteresis thresholding
    - Tested with different threshold pairs: (50,100), (30,70), (80,160), (100,200)

## Libraries:
- OpenCV (image processing)
- NumPy (math operations)
- Matplotlib (display results)

## Result:
- Multiple plots showing original image and edge detection results
- Comparison of all three methods side by side
- Different parameter settings for Canny detector

