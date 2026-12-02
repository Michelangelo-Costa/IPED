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

import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.Insets;
import java.text.NumberFormat;
import java.util.Set;

import javax.swing.BorderFactory;
import javax.swing.JComponent;
import javax.swing.JEditorPane;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JProgressBar;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.SwingConstants;
import javax.swing.SwingUtilities;

import org.apache.lucene.document.Document;

import iped.app.ui.AIGCDAnalysis.Level;
import iped.app.ui.AIGCDAnalysis.Limitation;
import iped.utils.LocalizedFormat;
import iped.utils.SimpleHTMLEncoder;

/**
 * Shows the result of the AI-generated content detection of the selected item:
 * this panel has the level and the score, and the component returned by
 * {@link #getDescription()} describes how to interpret them.
 */
public class AIGCDPanel extends JPanel {

    private static final long serialVersionUID = 1L;

    private static final String PARAGRAPH = "<p style='margin-top: 0; margin-bottom: 5'>"; //$NON-NLS-1$

    /** Some look and feels paint the background of text components even if they are not opaque. */
    private static final Color TRANSPARENT = new Color(0, 0, 0, 0);

    private JLabel overallLabel;
    private JPanel overallBadge;
    private JProgressBar imageBar;
    private JLabel imageScore;
    private JEditorPane descriptionText;
    private JScrollPane description;

    public AIGCDPanel() {
        setLayout(new BorderLayout(8, 8));
        setBorder(BorderFactory.createEmptyBorder(12, 12, 0, 12));

        add(buildHeader(), BorderLayout.NORTH);
        add(buildScores(), BorderLayout.CENTER);
        add(buildNote(), BorderLayout.SOUTH);
        description = buildDescription();

        display(AIGCDAnalysis.empty());
    }

    /**
     * @return the descriptive analysis of the selected item. It is a separate
     *         component because it needs more room than this panel has.
     */
    public JComponent getDescription() {
        return description;
    }

    private JPanel buildHeader() {
        JPanel panel = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 0));

        JLabel title = new JLabel(Messages.getString("AIGCDPanel.Title")); //$NON-NLS-1$
        title.setFont(title.getFont().deriveFont(Font.BOLD, 13f));
        panel.add(title);

        overallBadge = new JPanel();
        overallBadge.setPreferredSize(new Dimension(90, 22));
        overallBadge.setLayout(new BorderLayout());
        overallLabel = new JLabel("", SwingConstants.CENTER); //$NON-NLS-1$
        overallLabel.setFont(overallLabel.getFont().deriveFont(Font.BOLD, 11f));
        overallLabel.setForeground(Color.WHITE);
        overallBadge.add(overallLabel, BorderLayout.CENTER);
        panel.add(overallBadge);

        return panel;
    }

    private JPanel buildScores() {
        JPanel panel = new JPanel(new GridBagLayout());
        panel.setBorder(BorderFactory.createTitledBorder(Messages.getString("AIGCDPanel.ScoresByModality"))); //$NON-NLS-1$

        GridBagConstraints lc = new GridBagConstraints();
        lc.anchor = GridBagConstraints.WEST;
        lc.insets = new Insets(4, 6, 4, 8);
        lc.gridx = 0;

        GridBagConstraints bc = new GridBagConstraints();
        bc.fill = GridBagConstraints.HORIZONTAL;
        bc.insets = new Insets(4, 0, 4, 8);
        bc.gridx = 1;
        bc.weightx = 1.0;

        GridBagConstraints sc = new GridBagConstraints();
        sc.anchor = GridBagConstraints.EAST;
        sc.insets = new Insets(4, 0, 4, 6);
        sc.gridx = 2;

        imageBar = new JProgressBar(0, 100);
        imageBar.setStringPainted(false);
        imageBar.setPreferredSize(new Dimension(200, 18));
        imageScore = new JLabel();
        imageScore.setFont(imageScore.getFont().deriveFont(Font.BOLD, 11f));
        imageScore.setPreferredSize(new Dimension(55, 18));

        lc.gridy = bc.gridy = sc.gridy = 0;
        panel.add(new JLabel(Messages.getString("AIGCDPanel.Image") + ":"), lc); //$NON-NLS-1$ //$NON-NLS-2$
        panel.add(imageBar, bc);
        panel.add(imageScore, sc);

        return panel;
    }

    /** The note wraps its text, since it must be entirely visible in a narrow panel. */
    private JTextArea buildNote() {
        JTextArea note = new JTextArea(Messages.getString("AIGCDPanel.Footer"), 2, 0); //$NON-NLS-1$
        note.setLineWrap(true);
        note.setWrapStyleWord(true);
        note.setEditable(false);
        note.setFocusable(false);
        note.setOpaque(false);
        note.setBackground(TRANSPARENT);
        note.setBorder(BorderFactory.createEmptyBorder(0, 8, 0, 8));
        note.setForeground(Color.GRAY);
        note.setFont(new JLabel().getFont().deriveFont(Font.ITALIC, 10f));
        return note;
    }

    private JScrollPane buildDescription() {
        descriptionText = new JEditorPane("text/html", ""); //$NON-NLS-1$ //$NON-NLS-2$
        descriptionText.setEditable(false);
        descriptionText.setOpaque(false);
        // uses the font and the color of the current UI theme
        descriptionText.putClientProperty(JEditorPane.HONOR_DISPLAY_PROPERTIES, Boolean.TRUE);
        descriptionText.setFont(new JLabel().getFont());

        JScrollPane scroll = new JScrollPane(descriptionText, JScrollPane.VERTICAL_SCROLLBAR_AS_NEEDED,
                JScrollPane.HORIZONTAL_SCROLLBAR_NEVER);
        scroll.getViewport().setOpaque(false);
        scroll.setBorder(BorderFactory.createTitledBorder(Messages.getString("AIGCDPanel.Analysis"))); //$NON-NLS-1$
        scroll.setMinimumSize(new Dimension(0, 60));
        return scroll;
    }

    public void loadDoc(Document doc) {
        AIGCDAnalysis analysis = doc == null ? AIGCDAnalysis.empty() : AIGCDAnalysis.of(doc);
        SwingUtilities.invokeLater(() -> display(analysis));
    }

    private void display(AIGCDAnalysis analysis) {
        Level level = analysis.getLevel();
        String levelName = getLevelName(level);
        Color color = getColor(level);

        overallLabel.setText(levelName);
        overallBadge.setBackground(color);
        imageBar.setForeground(color);
        imageBar.setValue(analysis.getPercent());
        imageScore.setForeground(color.darker());
        imageScore.setText(level == Level.NA ? levelName : analysis.getPercent() + "%"); //$NON-NLS-1$

        descriptionText.setText(describe(analysis));
        descriptionText.setCaretPosition(0);
    }

    private static String getLevelName(Level level) {
        switch (level) {
            case HIGH:
                return Messages.getString("AIGCDPanel.High"); //$NON-NLS-1$
            case MEDIUM:
                return Messages.getString("AIGCDPanel.Medium"); //$NON-NLS-1$
            case LOW:
                return Messages.getString("AIGCDPanel.Low"); //$NON-NLS-1$
            default:
                return Messages.getString("AIGCDPanel.NA"); //$NON-NLS-1$
        }
    }

    private static Color getColor(Level level) {
        switch (level) {
            case HIGH:
                return new Color(200, 50, 50);
            case MEDIUM:
                return new Color(220, 140, 0);
            case LOW:
                return new Color(60, 160, 60);
            default:
                return Color.GRAY;
        }
    }

    static String describe(AIGCDAnalysis analysis) {
        Level level = analysis.getLevel();
        StringBuilder sb = new StringBuilder("<html><body>"); //$NON-NLS-1$
        if (level == Level.NA) {
            sb.append(getText("AIGCDPanel.Interpretation.NA")); //$NON-NLS-1$
        } else {
            addSection(sb, "AIGCDPanel.Result", getLevelName(level) + " (" + analysis.getPercent() + "%)"); //$NON-NLS-1$ //$NON-NLS-2$ //$NON-NLS-3$
            addSection(sb, "AIGCDPanel.Interpretation", getInterpretation(level)); //$NON-NLS-1$
            addLimitations(sb, analysis);
            addSection(sb, "AIGCDPanel.NextStep", Messages.getString("AIGCDPanel.NextStep.Text")); //$NON-NLS-1$ //$NON-NLS-2$
            addDetector(sb, analysis);
        }
        return sb.append("</body></html>").toString(); //$NON-NLS-1$
    }

    private static String getInterpretation(Level level) {
        switch (level) {
            case HIGH:
                return Messages.getString("AIGCDPanel.Interpretation.High"); //$NON-NLS-1$
            case MEDIUM:
                return Messages.getString("AIGCDPanel.Interpretation.Medium"); //$NON-NLS-1$
            default:
                return Messages.getString("AIGCDPanel.Interpretation.Low"); //$NON-NLS-1$
        }
    }

    private static void addLimitations(StringBuilder sb, AIGCDAnalysis analysis) {
        Set<Limitation> limitations = analysis.getLimitations();
        if (limitations.isEmpty()) {
            // cases of previous versions do not have the data needed to tell that there are no limitations
            if (analysis.detector != null) {
                addSection(sb, "AIGCDPanel.Limitations", Messages.getString("AIGCDPanel.Limitation.None")); //$NON-NLS-1$ //$NON-NLS-2$
            }
            return;
        }
        sb.append(PARAGRAPH).append("<b>").append(getText("AIGCDPanel.Limitations")).append(":</b>"); //$NON-NLS-1$ //$NON-NLS-2$ //$NON-NLS-3$
        for (Limitation limitation : limitations) {
            sb.append("<br>&bull; ").append(SimpleHTMLEncoder.htmlEncode(getMessage(limitation, analysis))); //$NON-NLS-1$
        }
        sb.append("</p>"); //$NON-NLS-1$
    }

    private static String getMessage(Limitation limitation, AIGCDAnalysis analysis) {
        switch (limitation) {
            case SMALL_IMAGE:
                NumberFormat format = LocalizedFormat.getDecimalInstance("0.0"); //$NON-NLS-1$
                return Messages.getString("AIGCDPanel.Limitation.SmallImage", format.format(analysis.scale)); //$NON-NLS-1$
            case PARTIAL_AREA:
                return Messages.getString("AIGCDPanel.Limitation.PartialArea", getAreaPercent(analysis)); //$NON-NLS-1$
            case JPEG:
                return Messages.getString("AIGCDPanel.Limitation.Jpeg"); //$NON-NLS-1$
            default:
                return Messages.getString("AIGCDPanel.Limitation.Camera", analysis.camera); //$NON-NLS-1$
        }
    }

    private static String getAreaPercent(AIGCDAnalysis analysis) {
        return String.valueOf(Math.round(analysis.analyzedArea * 100));
    }

    private static void addDetector(StringBuilder sb, AIGCDAnalysis analysis) {
        if (analysis.detector == null) {
            addSection(sb, "AIGCDPanel.Detector", Messages.getString("AIGCDPanel.Detector.NotRecorded")); //$NON-NLS-1$ //$NON-NLS-2$
            return;
        }
        addSection(sb, "AIGCDPanel.Detector", analysis.detector + ", " + analysis.runtime); //$NON-NLS-1$ //$NON-NLS-2$
        if (!Float.isNaN(analysis.analyzedArea)) {
            addSection(sb, "AIGCDPanel.AnalyzedArea", getAreaPercent(analysis) + "%"); //$NON-NLS-1$ //$NON-NLS-2$
        }
        if (analysis.modelSha256 != null) {
            // long words are not wrapped by the HTML view, so the hash is split in lines
            sb.append(PARAGRAPH).append("<b>").append(getText("AIGCDPanel.ModelSha256")).append(":</b><br>") //$NON-NLS-1$ //$NON-NLS-2$ //$NON-NLS-3$
                    .append(analysis.modelSha256.replaceAll("(.{32})(?=.)", "$1<br>")).append("</p>"); //$NON-NLS-1$ //$NON-NLS-2$ //$NON-NLS-3$
        }
    }

    private static void addSection(StringBuilder sb, String titleKey, String text) {
        sb.append(PARAGRAPH).append("<b>").append(getText(titleKey)).append(":</b> ") //$NON-NLS-1$ //$NON-NLS-2$
                .append(SimpleHTMLEncoder.htmlEncode(text)).append("</p>"); //$NON-NLS-1$
    }

    private static String getText(String key) {
        return SimpleHTMLEncoder.htmlEncode(Messages.getString(key));
    }
}
