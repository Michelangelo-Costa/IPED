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

import java.awt.image.BufferedImage;
import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

import javax.imageio.ImageIO;

import org.apache.commons.codec.digest.DigestUtils;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import iped.configuration.Configurable;
import iped.data.IItem;
import iped.engine.config.Configuration;
import iped.engine.config.ConfigurationManager;
import iped.engine.config.EnableTaskProperty;
import iped.engine.task.AbstractTask;

/**
 * Detects AI-generated images using a ConvNeXt V2 Base ONNX model.
 *
 * Model: https://huggingface.co/xRayon/convnext-ai-images-detector
 *
 * Place the model at: &lt;iped-root&gt;/models/convnext-ai-detector/model.onnx.
 * Score is stored as aigcd:score:image (0.0 = human/real, 1.0 = AI-generated).
 * The other properties identify the detector and how the image was analyzed, so
 * the examiner can interpret and reproduce the result.
 */
public class AIGCDTask extends AbstractTask {

    public static final String ENABLE_PARAM = "enableAIGCDDetector"; //$NON-NLS-1$
    public static final String SCORE_IMAGE_FIELD = "aigcd:score:image"; //$NON-NLS-1$

    /** Name of the detector that produced the score. */
    public static final String DETECTOR_IMAGE_FIELD = "aigcd:detector:image"; //$NON-NLS-1$
    /** SHA-256 of the model file used by the detector. */
    public static final String MODEL_SHA256_IMAGE_FIELD = "aigcd:modelSha256:image"; //$NON-NLS-1$
    /** Library (and version) that executed the model. */
    public static final String RUNTIME_IMAGE_FIELD = "aigcd:runtime:image"; //$NON-NLS-1$
    /** Fraction (0 to 1) of the image area seen by the detector. */
    public static final String ANALYZED_AREA_IMAGE_FIELD = "aigcd:analyzedArea:image"; //$NON-NLS-1$
    /** How many times the image was enlarged (above 1) or reduced (below 1) before the analysis. */
    public static final String SCALE_IMAGE_FIELD = "aigcd:scale:image"; //$NON-NLS-1$

    private static final String MODEL_RELATIVE_PATH = "models/convnext-ai-detector/model.onnx"; //$NON-NLS-1$

    /** The model file can be replaced, so its name is only reported when its hash is the expected one. */
    private static final String MODEL_SHA256 = "d9b32082803010ab2eb701f193fd853373a3d49f8429bff7bb63ec8664f907fb"; //$NON-NLS-1$
    private static final String MODEL_NAME = "ConvNeXt V2 Base (xRayon)"; //$NON-NLS-1$
    private static final String UNKNOWN_MODEL_NAME = "Unknown model (model.onnx)"; //$NON-NLS-1$

    private static final Logger logger = LoggerFactory.getLogger(AIGCDTask.class);

    private static final AtomicBoolean init     = new AtomicBoolean(false);
    private static final AtomicBoolean finished = new AtomicBoolean(false);

    private static volatile boolean taskEnabled = false;
    private static volatile boolean modelLoaded = false;
    private static volatile OrtEnvironment env;
    private static volatile OrtSession session;
    private static volatile String modelSha256;
    private static volatile String runtimeVersion;

    @Override
    public boolean isEnabled() {
        return taskEnabled;
    }

    @Override
    public List<Configurable<?>> getConfigurables() {
        return Arrays.asList(new EnableTaskProperty(ENABLE_PARAM));
    }

    @Override
    public void init(ConfigurationManager configurationManager) throws Exception {
        synchronized (init) {
            if (init.get()) {
                return;
            }
            taskEnabled = configurationManager.getEnableTaskProperty(ENABLE_PARAM);
            if (!taskEnabled) {
                logger.info("Task disabled."); //$NON-NLS-1$
                init.set(true);
                return;
            }

            File modelFile = new File(Configuration.getInstance().appRoot, MODEL_RELATIVE_PATH);
            if (!modelFile.exists()) {
                logger.warn("convnext-ai-detector model not found at {}. Task will be skipped.", //$NON-NLS-1$
                        modelFile.getAbsolutePath());
                init.set(true);
                return;
            }

            try {
                env = OrtEnvironment.getEnvironment();
                session = env.createSession(modelFile.getAbsolutePath(), new OrtSession.SessionOptions());
                runtimeVersion = "ONNX Runtime " + env.getVersion(); //$NON-NLS-1$
                modelSha256 = sha256(modelFile);
                modelLoaded = true;
                logger.info("Model loaded from {}: {}, SHA-256 {}, {}", modelFile.getAbsolutePath(), //$NON-NLS-1$
                        getModelName(), modelSha256, runtimeVersion);
            } catch (Exception e) {
                logger.error("Failed to load model.", e); //$NON-NLS-1$
            }
            init.set(true);
        }
    }

    @Override
    public void finish() throws Exception {
        synchronized (finished) {
            if (!finished.get()) {
                if (session != null) {
                    session.close();
                    session = null;
                }
                if (env != null) {
                    env.close();
                    env = null;
                }
                finished.set(true);
            }
        }
    }

    @Override
    protected void process(IItem item) throws Exception {
        if (!taskEnabled || !modelLoaded || !item.isToAddToCase() || !isImage(item)) {
            return;
        }

        try (InputStream stream = item.getBufferedInputStream()) {
            if (stream == null) {
                return;
            }
            BufferedImage image = ImageIO.read(stream);
            if (image == null) {
                return;
            }
            float score = runInference(image);
            item.setExtraAttribute(SCORE_IMAGE_FIELD, score);
            item.setExtraAttribute(DETECTOR_IMAGE_FIELD, getModelName());
            item.setExtraAttribute(MODEL_SHA256_IMAGE_FIELD, modelSha256);
            item.setExtraAttribute(RUNTIME_IMAGE_FIELD, runtimeVersion);
            item.setExtraAttribute(ANALYZED_AREA_IMAGE_FIELD,
                    ImagePreprocessor.getAnalyzedArea(image.getWidth(), image.getHeight()));
            item.setExtraAttribute(SCALE_IMAGE_FIELD, ImagePreprocessor.getScale(image.getWidth(), image.getHeight()));
        } catch (Exception e) {
            logger.warn("Error processing item {}: {}", item.getName(), e.getMessage()); //$NON-NLS-1$
        }
    }

    private boolean isImage(IItem item) {
        String mime = item.getMediaType() != null ? item.getMediaType().toString() : ""; //$NON-NLS-1$
        return mime.startsWith("image/"); //$NON-NLS-1$
    }

    private static String getModelName() {
        return MODEL_SHA256.equals(modelSha256) ? MODEL_NAME : UNKNOWN_MODEL_NAME;
    }

    private static String sha256(File file) throws IOException {
        try (InputStream stream = new BufferedInputStream(new FileInputStream(file))) {
            return DigestUtils.sha256Hex(stream);
        }
    }

    private float runInference(BufferedImage image) throws Exception {
        float[] tensorData = ImagePreprocessor.toTensor(image);
        long[] shape = { 1, 3, ImagePreprocessor.CROP_SIZE, ImagePreprocessor.CROP_SIZE };
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorData), shape);
                OrtSession.Result result = session.run(
                        Collections.singletonMap(session.getInputNames().iterator().next(), tensor))) {

            float[][] logits = (float[][]) result.get(0).getValue();
            // Model output: [0] = real score, [1] = AI-generated score
            float expReal = (float) Math.exp(logits[0][0]);
            float expAI   = (float) Math.exp(logits[0][1]);
            return expAI / (expReal + expAI);
        }
    }
}
