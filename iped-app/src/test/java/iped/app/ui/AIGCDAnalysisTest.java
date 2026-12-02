package iped.app.ui;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.io.File;
import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.MessageFormat;
import java.util.EnumSet;
import java.util.Properties;
import java.util.Set;
import java.util.TreeSet;

import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.StoredField;
import org.apache.lucene.document.StringField;
import org.junit.Test;

import iped.app.ui.AIGCDAnalysis.Level;
import iped.app.ui.AIGCDAnalysis.Limitation;

public class AIGCDAnalysisTest {

    private static final float PHOTO_AREA = 0.59f;
    private static final float PHOTO_SCALE = 0.08f;

    private static AIGCDAnalysis analysis(float score, float area, float scale, String type, String camera) {
        return new AIGCDAnalysis(score, "detector", "hash", "runtime", area, scale, type, camera);
    }

    private static Level level(float score) {
        return analysis(score, PHOTO_AREA, PHOTO_SCALE, "image/png", null).getLevel();
    }

    @Test
    public void testLevelBounds() {
        assertEquals(Level.LOW, level(0f));
        assertEquals(Level.LOW, level(Math.nextDown(0.40f)));
        assertEquals(Level.MEDIUM, level(0.40f));
        assertEquals(Level.MEDIUM, level(Math.nextDown(0.70f)));
        assertEquals(Level.HIGH, level(0.70f));
        assertEquals(Level.HIGH, level(1f));
        assertEquals(Level.NA, level(Float.NaN));
        assertEquals(Level.NA, AIGCDAnalysis.empty().getLevel());
    }

    @Test
    public void testPercentNeverCrossesLevelBound() {
        assertEquals(69, analysis(0.6999f, PHOTO_AREA, PHOTO_SCALE, "image/png", null).getPercent());
        assertEquals(100, analysis(1f, PHOTO_AREA, PHOTO_SCALE, "image/png", null).getPercent());
        assertEquals(0, AIGCDAnalysis.empty().getPercent());
    }

    @Test
    public void testNoLimitation() {
        assertTrue(analysis(0.97f, 0.79f, 0.56f, "image/png", null).getLimitations().isEmpty());
        assertTrue(AIGCDAnalysis.empty().getLimitations().isEmpty());
    }

    @Test
    public void testSmallAndElongatedImage() {
        Set<Limitation> expected = EnumSet.of(Limitation.SMALL_IMAGE, Limitation.PARTIAL_AREA);
        assertEquals(expected, analysis(0.99f, 0.048f, 11.52f, "image/png", null).getLimitations());
        // 128 px is the smallest size not reported as a limitation
        assertTrue(analysis(0.99f, 0.79f, 288f / 128, "image/png", null).getLimitations().isEmpty());
        assertEquals(EnumSet.of(Limitation.SMALL_IMAGE),
                analysis(0.99f, 0.79f, 288f / 127, "image/png", null).getLimitations());
    }

    @Test
    public void testJpegOnlyMattersIfScoreIsNotHigh() {
        assertTrue(analysis(0.90f, PHOTO_AREA, PHOTO_SCALE, "image/jpeg", null).getLimitations().isEmpty());
        for (float score : new float[] { 0.02f, 0.5f }) {
            assertEquals(EnumSet.of(Limitation.JPEG),
                    analysis(score, PHOTO_AREA, PHOTO_SCALE, "image/jpeg", null).getLimitations());
        }
    }

    @Test
    public void testCameraOnlyMattersIfScoreIsNotLow() {
        assertEquals(EnumSet.of(Limitation.CAMERA),
                analysis(0.90f, PHOTO_AREA, PHOTO_SCALE, "image/jpeg", "ACME X1").getLimitations());
        assertEquals(EnumSet.of(Limitation.JPEG),
                analysis(0.02f, PHOTO_AREA, PHOTO_SCALE, "image/jpeg", "ACME X1").getLimitations());
    }

    @Test
    public void testReadFromIndex() {
        Document doc = new Document();
        doc.add(new StoredField("aigcd:score:image", 0.97515094f));
        doc.add(new StoredField("aigcd:analyzedArea:image", 0.79f));
        doc.add(new StoredField("aigcd:scale:image", 0.5625f));
        doc.add(new StringField("aigcd:detector:image", "ConvNeXt", Field.Store.YES));
        doc.add(new StringField("contentType", "image/jpeg", Field.Store.YES));
        doc.add(new StringField("image:Make", "ACME ", Field.Store.YES));
        doc.add(new StringField("image:Model", "X1", Field.Store.YES));
        AIGCDAnalysis analysis = AIGCDAnalysis.of(doc);
        assertEquals(0.97515094f, analysis.score, 0);
        assertEquals(97, analysis.getPercent());
        assertEquals(0.5625f, analysis.scale, 0);
        assertEquals("ConvNeXt", analysis.detector);
        assertEquals("ACME X1", analysis.camera);
    }

    /** Cases processed by the first version of the plugin only have the score. */
    @Test
    public void testReadFromOldCase() {
        Document doc = new Document();
        doc.add(new StoredField("aigcd:score:image", 0.5f));
        AIGCDAnalysis analysis = AIGCDAnalysis.of(doc);
        assertEquals(Level.MEDIUM, analysis.getLevel());
        assertNull(analysis.detector);
        assertNull(analysis.camera);
        assertTrue(Float.isNaN(analysis.analyzedArea));
        assertTrue(analysis.getLimitations().isEmpty());
        assertEquals(Level.NA, AIGCDAnalysis.of(new Document()).getLevel());
    }

    @Test
    public void testMessagesOfAllLanguages() throws IOException {
        Properties english = load("");
        Set<String> keys = new TreeSet<>();
        for (String key : english.stringPropertyNames()) {
            if (key.startsWith("AIGCDPanel.")) {
                keys.add(key);
            }
        }
        assertTrue(keys.size() > 20);
        for (String suffix : new String[] { "", "_pt_BR", "_de_DE", "_es_AR", "_fr_FR", "_it_IT" }) {
            Properties messages = load(suffix);
            for (String key : keys) {
                String message = messages.getProperty(key);
                String id = key + suffix;
                assertFalse(id, message == null || message.trim().isEmpty());
                // a single apostrophe is a MessageFormat quote: it would disappear and disable the {0} argument
                assertFalse(id, message.replace("''", "").contains("'"));
                boolean hasArgument = english.getProperty(key).contains("{0}");
                assertEquals(id, hasArgument, MessageFormat.format(message, "ARG").contains("ARG"));
            }
        }
    }

    private static Properties load(String suffix) throws IOException {
        File file = new File("resources/localization/iped-desktop-messages" + suffix + ".properties");
        Properties properties = new Properties();
        try (Reader reader = Files.newBufferedReader(file.toPath(), StandardCharsets.UTF_8)) {
            properties.load(reader);
        }
        return properties;
    }
}
