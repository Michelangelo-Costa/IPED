/*
 * This file is part of Indexador e Processador de Evidências Digitais (IPED).
 *
 * IPED is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * IPED is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with IPED.  If not, see <http://www.gnu.org/licenses/>.
 */
package iped.aigcd;

import java.awt.color.ColorSpace;
import java.awt.image.BufferedImage;
import java.awt.image.ColorModel;
import java.awt.image.ComponentColorModel;

/**
 * Prepares an image for the detector exactly as the model author does for
 * evaluation: resize the shorter side to 288 px, take the central 256x256 crop
 * and normalize it with the ImageNet statistics.
 *
 * The resize is an antialiased bilinear filter, equivalent to the one of Pillow
 * used by torchvision. Java2D interpolation must not be used here: it does not
 * apply antialiasing when shrinking an image, so the detector receives a
 * different texture and its scores change, mainly for large images.
 */
class ImagePreprocessor {

    static final int RESIZE_SIZE = 288;
    static final int CROP_SIZE = 256;

    private static final float[] MEAN = { 0.485f, 0.456f, 0.406f };
    private static final float[] STD = { 0.229f, 0.224f, 0.225f };

    /** Fixed-point precision of the filter weights, the same of Pillow for 8-bit images. */
    private static final int PRECISION_BITS = 22;
    private static final int ROUNDING = 1 << (PRECISION_BITS - 1);

    private ImagePreprocessor() {
    }

    /**
     * Weights used to compute each output pixel of the crop in one dimension:
     * pixel i is the weighted sum of the source pixels starting at start[i].
     */
    private static class Filter {
        final int[] start = new int[CROP_SIZE];
        final int[][] weights = new int[CROP_SIZE][];

        Filter(int sourceSize, int resizedSize) {
            int cropOffset = (int) Math.rint((resizedSize - CROP_SIZE) / 2.0);
            double scale = (double) sourceSize / resizedSize;
            double support = Math.max(scale, 1.0);
            for (int i = 0; i < CROP_SIZE; i++) {
                double center = (i + cropOffset + 0.5) * scale;
                int from = Math.max((int) (center - support + 0.5), 0);
                int to = Math.min((int) (center + support + 0.5), sourceSize);
                double[] values = new double[to - from];
                double sum = 0;
                for (int j = 0; j < values.length; j++) {
                    values[j] = Math.max(0.0, 1.0 - Math.abs((from + j - center + 0.5) / support));
                    sum += values[j];
                }
                start[i] = from;
                weights[i] = new int[values.length];
                for (int j = 0; j < values.length; j++) {
                    weights[i][j] = (int) (0.5 + values[j] / sum * (1 << PRECISION_BITS));
                }
            }
        }

        int firstSource() {
            return start[0];
        }

        int lastSource() {
            return start[CROP_SIZE - 1] + weights[CROP_SIZE - 1].length;
        }
    }

    /**
     * @return the input of the detector, in the [channel][row][column] order
     */
    static float[] toTensor(BufferedImage image) {
        byte[] rgb = resizeAndCrop(image);
        int pixels = CROP_SIZE * CROP_SIZE;
        float[] tensor = new float[3 * pixels];
        for (int i = 0; i < pixels; i++) {
            for (int c = 0; c < 3; c++) {
                tensor[c * pixels + i] = ((rgb[3 * i + c] & 0xFF) / 255.0f - MEAN[c]) / STD[c];
            }
        }
        return tensor;
    }

    /**
     * @return the central crop of the resized image, as interleaved RGB bytes
     */
    static byte[] resizeAndCrop(BufferedImage image) {
        int width = image.getWidth();
        int height = image.getHeight();
        Filter horizontal = new Filter(width, resizedWidth(width, height));
        Filter vertical = new Filter(height, resizedHeight(width, height));

        // Horizontal pass, only for the rows needed by the vertical pass.
        int firstRow = vertical.firstSource();
        int rows = vertical.lastSource() - firstRow;
        int rowSize = 3 * CROP_SIZE;
        byte[] partial = new byte[rows * rowSize];
        int[] sourceRow = new int[width];
        for (int y = 0; y < rows; y++) {
            readRow(image, firstRow + y, sourceRow);
            for (int x = 0; x < CROP_SIZE; x++) {
                int[] weights = horizontal.weights[x];
                int start = horizontal.start[x];
                int r = ROUNDING, g = ROUNDING, b = ROUNDING;
                for (int i = 0; i < weights.length; i++) {
                    int pixel = sourceRow[start + i];
                    r += ((pixel >> 16) & 0xFF) * weights[i];
                    g += ((pixel >> 8) & 0xFF) * weights[i];
                    b += (pixel & 0xFF) * weights[i];
                }
                int pos = y * rowSize + 3 * x;
                partial[pos] = toByte(r);
                partial[pos + 1] = toByte(g);
                partial[pos + 2] = toByte(b);
            }
        }

        byte[] result = new byte[CROP_SIZE * rowSize];
        for (int y = 0; y < CROP_SIZE; y++) {
            int[] weights = vertical.weights[y];
            int start = (vertical.start[y] - firstRow) * rowSize;
            for (int x = 0; x < rowSize; x++) {
                int value = ROUNDING;
                for (int i = 0; i < weights.length; i++) {
                    value += (partial[start + i * rowSize + x] & 0xFF) * weights[i];
                }
                result[y * rowSize + x] = toByte(value);
            }
        }
        return result;
    }

    /**
     * @return fraction (0 to 1) of the image area seen by the detector, since the
     *         borders are discarded by the central crop
     */
    static float getAnalyzedArea(int width, int height) {
        return (float) ((double) CROP_SIZE * CROP_SIZE / resizedWidth(width, height) / resizedHeight(width, height));
    }

    /**
     * @return how many times the image is enlarged (above 1) or reduced (below 1)
     *         before being analyzed
     */
    static float getScale(int width, int height) {
        return (float) RESIZE_SIZE / Math.min(width, height);
    }

    private static int resizedWidth(int width, int height) {
        return width <= height ? RESIZE_SIZE : (int) ((long) RESIZE_SIZE * width / height);
    }

    private static int resizedHeight(int width, int height) {
        return width <= height ? (int) ((long) RESIZE_SIZE * height / width) : RESIZE_SIZE;
    }

    /**
     * Reads a row as packed RGB. Grayscale samples are read directly from the
     * raster, because {@link BufferedImage#getRGB} changes their gamma.
     */
    private static void readRow(BufferedImage image, int y, int[] row) {
        ColorModel colorModel = image.getColorModel();
        if (colorModel instanceof ComponentColorModel && colorModel.getComponentSize(0) == 8
                && colorModel.getColorSpace().getType() == ColorSpace.TYPE_GRAY) {
            image.getRaster().getSamples(0, y, row.length, 1, 0, row);
            for (int x = 0; x < row.length; x++) {
                row[x] *= 0x010101;
            }
        } else {
            image.getRGB(0, y, row.length, 1, row, 0, row.length);
        }
    }

    /** The weights are positive and their sum is 1, so the value never leaves the 0-255 range by more than rounding. */
    private static byte toByte(int value) {
        return (byte) Math.min(value >> PRECISION_BITS, 255);
    }
}
