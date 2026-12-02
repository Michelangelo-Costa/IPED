package iped.aigcd;

import static org.junit.Assert.assertEquals;

import java.awt.image.BufferedImage;

import org.apache.commons.codec.digest.DigestUtils;
import org.junit.Test;

/**
 * The expected hashes were computed with Pillow 12.2.0 (bilinear resize of the
 * shorter side to 288 px and 256x256 central crop, as done by the torchvision
 * transforms of the model author) for the same synthetic images. Any difference
 * in a single pixel fails the test.
 */
public class ImagePreprocessorTest {

    private static int red(int x, int y) {
        return (x * x / 7 + 3 * y) & 0xFF;
    }

    private static int green(int x, int y) {
        return (x * y / 5 + 11 * x) & 0xFF;
    }

    private static int blue(int x, int y) {
        return ((x ^ y) * 5 + y * y / 9) & 0xFF;
    }

    private static BufferedImage createImage(int width, int height, int type) {
        BufferedImage image = new BufferedImage(width, height, type);
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                image.setRGB(x, y, 0xFF000000 | red(x, y) << 16 | green(x, y) << 8 | blue(x, y));
            }
        }
        return image;
    }

    private static void assertCrop(int width, int height, String expectedSha256) {
        for (int type : new int[] { BufferedImage.TYPE_INT_RGB, BufferedImage.TYPE_3BYTE_BGR,
                BufferedImage.TYPE_4BYTE_ABGR }) {
            byte[] crop = ImagePreprocessor.resizeAndCrop(createImage(width, height, type));
            assertEquals(width + "x" + height + " type " + type, expectedSha256, DigestUtils.sha256Hex(crop));
        }
    }

    @Test
    public void testReducedImages() {
        assertCrop(1600, 1200, "6a1b2d42310ddfddd1f4d82831f79f879385e4c75638a61fa1839769e75e4f39");
        assertCrop(1200, 1600, "f59603df9aedd4507d9424be7bb4f4be02f774185a670f8b04c7b3e4066b010e");
        assertCrop(500, 375, "a50bf42b444741054737ed3b6c1b9c0d4483383b3a17f90c37a87bb3faac2ad8");
    }

    @Test
    public void testImageNotResized() {
        assertCrop(288, 288, "7633d4fbd0611142b838deca38554131954f7affc0b4bc04e64efba60cd9c537");
    }

    @Test
    public void testEnlargedImages() {
        assertCrop(32, 32, "ef050e4fb08325b47de07f7a929a74a17a95eb5b384b376ff05fa56467d48efd");
        assertCrop(408, 25, "f1dde85e7d69036a98b03ad190f85f2a201d48d30b2c411dd3a1fc3a8e9f9a40");
        assertCrop(301, 257, "c4f9db58feb09e2bf7d1ec67b10004a8443556694e790e182cd11ae12c4cd23f");
    }

    @Test
    public void testGrayscaleImageKeepsItsValues() {
        BufferedImage image = new BufferedImage(640, 480, BufferedImage.TYPE_BYTE_GRAY);
        for (int y = 0; y < 480; y++) {
            for (int x = 0; x < 640; x++) {
                image.getRaster().setSample(x, y, 0, red(x, y));
            }
        }
        assertEquals("a12756d6eca9b50ffdbfcc83c6d54a52e0b70a221e439524d786402ae5e0e133",
                DigestUtils.sha256Hex(ImagePreprocessor.resizeAndCrop(image)));
    }

    @Test
    public void testExtremeAspectRatio() {
        assertEquals(3 * 256 * 256, ImagePreprocessor.resizeAndCrop(createImage(1, 1, BufferedImage.TYPE_INT_RGB)).length);
        assertEquals(3 * 256 * 256, ImagePreprocessor.resizeAndCrop(createImage(5000, 1, BufferedImage.TYPE_INT_RGB)).length);
    }

    @Test
    public void testTensorIsNormalizedByChannel() {
        BufferedImage image = new BufferedImage(300, 300, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < 300; y++) {
            for (int x = 0; x < 300; x++) {
                image.setRGB(x, y, 0xFF8000);
            }
        }
        float[] tensor = ImagePreprocessor.toTensor(image);
        int pixels = 256 * 256;
        assertEquals(3 * pixels, tensor.length);
        for (int i : new int[] { 0, pixels / 2, pixels - 1 }) {
            assertEquals((1 - 0.485) / 0.229, tensor[i], 1e-5);
            assertEquals((128 / 255.0 - 0.456) / 0.224, tensor[pixels + i], 1e-5);
            assertEquals((0 - 0.406) / 0.225, tensor[2 * pixels + i], 1e-5);
        }
    }

    @Test
    public void testAnalyzedAreaAndScale() {
        assertEquals(0.790, ImagePreprocessor.getAnalyzedArea(512, 512), 0.001);
        assertEquals(0.593, ImagePreprocessor.getAnalyzedArea(4608, 3456), 0.001);
        assertEquals(0.593, ImagePreprocessor.getAnalyzedArea(3456, 4608), 0.001);
        assertEquals(0.048, ImagePreprocessor.getAnalyzedArea(408, 25), 0.001);
        assertEquals(9.0, ImagePreprocessor.getScale(32, 32), 0.001);
        assertEquals(0.5625, ImagePreprocessor.getScale(512, 512), 0.0001);
    }
}
