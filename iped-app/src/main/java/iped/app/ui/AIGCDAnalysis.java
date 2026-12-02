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
package iped.app.ui;

import java.util.EnumSet;
import java.util.Set;

import org.apache.lucene.document.Document;

import iped.aigcd.AIGCDTask;
import iped.properties.BasicProps;
import iped.properties.ExtraProperties;

/**
 * Result of the AI-generated content detection of an item, read from the case
 * index, and the known limitations of the detector that apply to that item.
 *
 * The limitations come from fixed rules over properties of the file, so the same
 * item always has the same description. They do not explain why the model gave
 * the score.
 */
class AIGCDAnalysis {

    /** Lower bounds of the levels. They must match the score ranges of AIFiltersConfig.json. */
    private static final float HIGH_THRESHOLD = 0.70f;
    private static final float MEDIUM_THRESHOLD = 0.40f;

    /** Images with the shorter side below 128 px are enlarged more than this to reach the 288 px used by the model. */
    private static final float MAX_RELIABLE_SCALE = 2.25f;

    /** Below this fraction, most of the image was not seen by the detector. */
    private static final float MIN_ANALYZED_AREA = 0.5f;

    private static final String JPEG_TYPE = "image/jpeg"; //$NON-NLS-1$
    private static final String CAMERA_MAKE_FIELD = ExtraProperties.IMAGE_META_PREFIX + "Make"; //$NON-NLS-1$
    private static final String CAMERA_MODEL_FIELD = ExtraProperties.IMAGE_META_PREFIX + "Model"; //$NON-NLS-1$

    enum Level {
        NA, LOW, MEDIUM, HIGH
    }

    enum Limitation {
        /** Very small image, enlarged many times before the analysis. */
        SMALL_IMAGE,
        /** Elongated image, with most of its area discarded by the central crop. */
        PARTIAL_AREA,
        /** JPEG compression may erase the traces searched by the detector, so a score that is not high says little. */
        JPEG,
        /** Real photos from cameras and smartphones may receive high scores. */
        CAMERA
    }

    final float score;
    final String detector;
    final String modelSha256;
    final String runtime;
    final float analyzedArea;
    final float scale;
    final String contentType;
    final String camera;

    AIGCDAnalysis(float score, String detector, String modelSha256, String runtime, float analyzedArea, float scale,
            String contentType, String camera) {
        this.score = score;
        this.detector = detector;
        this.modelSha256 = modelSha256;
        this.runtime = runtime;
        this.analyzedArea = analyzedArea;
        this.scale = scale;
        this.contentType = contentType;
        this.camera = camera;
    }

    static AIGCDAnalysis of(Document doc) {
        return new AIGCDAnalysis(getFloat(doc, AIGCDTask.SCORE_IMAGE_FIELD), doc.get(AIGCDTask.DETECTOR_IMAGE_FIELD),
                doc.get(AIGCDTask.MODEL_SHA256_IMAGE_FIELD), doc.get(AIGCDTask.RUNTIME_IMAGE_FIELD),
                getFloat(doc, AIGCDTask.ANALYZED_AREA_IMAGE_FIELD), getFloat(doc, AIGCDTask.SCALE_IMAGE_FIELD),
                doc.get(BasicProps.CONTENTTYPE), getCamera(doc));
    }

    /** Analysis shown when no item is selected. */
    static AIGCDAnalysis empty() {
        return new AIGCDAnalysis(Float.NaN, null, null, null, Float.NaN, Float.NaN, null, null);
    }

    private static float getFloat(Document doc, String field) {
        String value = doc.get(field);
        if (value == null || value.isEmpty()) {
            return Float.NaN;
        }
        try {
            return Float.parseFloat(value);
        } catch (NumberFormatException e) {
            return Float.NaN;
        }
    }

    private static String getCamera(Document doc) {
        String make = doc.get(CAMERA_MAKE_FIELD);
        String model = doc.get(CAMERA_MODEL_FIELD);
        String camera = ((make == null ? "" : make.trim()) + " " + (model == null ? "" : model.trim())).trim(); //$NON-NLS-1$ //$NON-NLS-2$ //$NON-NLS-3$
        return camera.isEmpty() ? null : camera;
    }

    Level getLevel() {
        if (Float.isNaN(score) || score < 0) {
            return Level.NA;
        }
        if (score >= HIGH_THRESHOLD) {
            return Level.HIGH;
        }
        if (score >= MEDIUM_THRESHOLD) {
            return Level.MEDIUM;
        }
        return Level.LOW;
    }

    /**
     * Truncates (instead of rounding) the score to a percentage, so the displayed
     * value never crosses a level boundary: a 0.6951 score is shown as 69% (Medium).
     */
    int getPercent() {
        return getLevel() == Level.NA ? 0 : Math.min(100, (int) (score * 100));
    }

    Set<Limitation> getLimitations() {
        Set<Limitation> limitations = EnumSet.noneOf(Limitation.class);
        Level level = getLevel();
        if (level == Level.NA) {
            return limitations;
        }
        if (scale > MAX_RELIABLE_SCALE) {
            limitations.add(Limitation.SMALL_IMAGE);
        }
        if (analyzedArea < MIN_ANALYZED_AREA) {
            limitations.add(Limitation.PARTIAL_AREA);
        }
        if (level != Level.HIGH && JPEG_TYPE.equals(contentType)) {
            limitations.add(Limitation.JPEG);
        }
        if (level != Level.LOW && camera != null) {
            limitations.add(Limitation.CAMERA);
        }
        return limitations;
    }
}
