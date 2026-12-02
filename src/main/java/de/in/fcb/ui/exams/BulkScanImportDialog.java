package de.in.fcb.ui.exams;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

import javax.imageio.ImageIO;

import com.vaadin.flow.component.UI;
import com.vaadin.flow.component.button.Button;
import com.vaadin.flow.component.button.ButtonVariant;
import com.vaadin.flow.component.checkbox.Checkbox;
import com.vaadin.flow.component.combobox.ComboBox;
import com.vaadin.flow.component.dialog.Dialog;
import com.vaadin.flow.component.html.Div;
import com.vaadin.flow.component.html.Image;
import com.vaadin.flow.component.html.Span;
import com.vaadin.flow.component.icon.VaadinIcon;
import com.vaadin.flow.component.notification.Notification;
import com.vaadin.flow.component.orderedlayout.FlexComponent.Alignment;
import com.vaadin.flow.component.orderedlayout.HorizontalLayout;
import com.vaadin.flow.component.orderedlayout.VerticalLayout;
import com.vaadin.flow.component.progressbar.ProgressBar;
import com.vaadin.flow.component.tabs.TabSheet;
import com.vaadin.flow.component.textfield.TextField;
import com.vaadin.flow.component.upload.Upload;
import com.vaadin.flow.component.upload.receivers.FileBuffer;
import com.vaadin.flow.component.upload.receivers.FileData;
import com.vaadin.flow.component.upload.receivers.MultiFileBuffer;
import com.vaadin.flow.server.streams.DownloadHandler;
import com.vaadin.flow.server.streams.DownloadResponse;
import com.vaadin.flow.theme.lumo.LumoUtility;

import de.in.fcb.exams.BulkScanImportService;
import de.in.fcb.exams.BulkScanImportService.AnalysisProgress;
import de.in.fcb.exams.BulkScanImportService.ExamCandidate;
import de.in.fcb.exams.BulkScanImportService.FileProgressItem;
import de.in.fcb.exams.BulkScanImportService.PreparationResult;
import de.in.fcb.exams.BulkScanImportService.UploadedTempFile;
import de.in.fcb.exams.RedactionBox;
import de.in.fcb.exams.Student;

/**
 * Dialog for bulk-importing multiple individual PDFs/images or merging a
 * simplex-duplex scanner stack, running AI header splitting &amp; name detection,
 * previewing suggested redactions, and mapping each submission to unassigned
 * students.
 */
public class BulkScanImportDialog extends Dialog {

    private final BulkScanImportService bulkImportService;

    private UUID assignmentId;
    private Runnable onImportedCallback;
    private List<Student> unassignedStudents = List.of();
    private PreparationResult currentResult;
    private List<ExamCandidate> candidates = new ArrayList<>();

    private final Span summaryBanner = new Span();
    private final ProgressBar analysisProgressBar = new ProgressBar();
    private final Span analysisProgressLabel = new Span();
    private final VerticalLayout mappingList = new VerticalLayout();
    private final Button commitButton = new Button();

    public BulkScanImportDialog(BulkScanImportService bulkImportService) {
        this.bulkImportService = bulkImportService;

        setWidth("1080px");
        setMaxWidth("96vw");
        setHeight("86vh");
        setCloseOnOutsideClick(false);
        addOpenedChangeListener(e -> {
            if (!e.isOpened()) {
                cleanupTempFiles();
            }
        });
    }

    public void openForAssignment(UUID assignmentId, Runnable onImportedCallback) {
        cleanupTempFiles();
        this.assignmentId = assignmentId;
        this.onImportedCallback = onImportedCallback;
        this.unassignedStudents = bulkImportService.findUnassignedStudents(assignmentId);
        this.candidates = new ArrayList<>();

        setHeaderTitle(getTranslation("exams.bulk.dialog.title"));
        removeAll();
        getFooter().removeAll();

        VerticalLayout root = new VerticalLayout();
        root.setSizeFull();
        root.setPadding(false);
        root.setSpacing(true);

        TabSheet modeTabs = new TabSheet();
        modeTabs.setWidthFull();
        modeTabs.add(getTranslation("exams.bulk.tab.individual"), buildIndividualTab());
        modeTabs.add(getTranslation("exams.bulk.tab.simplex-duplex"), buildBatchTab());

        summaryBanner.addClassNames(LumoUtility.FontSize.SMALL, LumoUtility.TextColor.SECONDARY);
        summaryBanner.setVisible(false);

        analysisProgressBar.setWidthFull();
        analysisProgressBar.setVisible(false);
        analysisProgressLabel.addClassNames(LumoUtility.FontSize.SMALL, LumoUtility.TextColor.PRIMARY);
        analysisProgressLabel.setVisible(false);

        mappingList.setWidthFull();
        mappingList.setPadding(false);
        mappingList.setSpacing(true);

        Div scrollArea = new Div(mappingList);
        scrollArea.setWidthFull();
        scrollArea.getStyle().set("overflow-y", "auto").set("flex", "1 1 auto");

        root.add(modeTabs, analysisProgressBar, analysisProgressLabel, summaryBanner, scrollArea);
        root.expand(scrollArea);
        add(root);

        Button cancelBtn = new Button(getTranslation("admin.button.cancel"), e -> close());
        commitButton.setText(getTranslation("exams.bulk.button.commit", 0));
        commitButton.setIcon(VaadinIcon.CHECK.create());
        commitButton.addThemeVariants(ButtonVariant.LUMO_PRIMARY);
        commitButton.setEnabled(false);
        commitButton.addClickListener(e -> commitImport());

        getFooter().add(cancelBtn, commitButton);
        open();
    }

    private VerticalLayout buildIndividualTab() {
        MultiFileBuffer buffer = new MultiFileBuffer();
        Upload upload = new Upload(buffer);
        upload.setAcceptedFileTypes(".pdf", ".png", ".jpg", ".jpeg");
        upload.setMaxFiles(60);
        upload.setWidthFull();

        Checkbox skipBlank = new Checkbox(getTranslation("exams.bulk.option.skip-blank"), true);
        Checkbox useAi = new Checkbox(getTranslation("exams.bulk.option.ai-headers"), true);

        Button analyzeBtn = new Button(getTranslation("exams.bulk.button.analyze-files"), VaadinIcon.MAGIC.create());
        analyzeBtn.addThemeVariants(ButtonVariant.LUMO_PRIMARY);
        analyzeBtn.addClickListener(e -> {
            Set<String> names = buffer.getFiles();
            if (names.isEmpty()) {
                Notification.show(getTranslation("exams.bulk.error.no-files"), 3000, Notification.Position.MIDDLE);
                return;
            }
            List<UploadedTempFile> files = new ArrayList<>();
            for (String name : names) {
                FileData fileData = buffer.getFileData(name);
                if (fileData != null && fileData.getFile() != null) {
                    files.add(new UploadedTempFile(name, fileData.getFile()));
                }
            }
            UI ui = UI.getCurrent();
            analyzeBtn.setEnabled(false);
            commitButton.setEnabled(false);
            summaryBanner.setVisible(false);
            analysisProgressBar.setVisible(true);
            analysisProgressBar.setIndeterminate(true);
            analysisProgressLabel.setVisible(true);
            analysisProgressLabel.setText(getTranslation("exams.bulk.progress.starting"));

            boolean skip = skipBlank.getValue();
            boolean ai = useAi.getValue();
            CompletableFuture.runAsync(() -> {
                try {
                    PreparationResult res = bulkImportService.prepareFromIndividualTempFiles(
                            assignmentId, files, skip, ai,
                            progress -> ui.access(() -> renderLiveProgress(progress)));
                    ui.access(() -> {
                        analysisProgressBar.setVisible(false);
                        analysisProgressLabel.setVisible(false);
                        analyzeBtn.setEnabled(true);
                        applyPreparationResult(res);
                    });
                } catch (Throwable ex) {
                    ui.access(() -> {
                        analysisProgressBar.setVisible(false);
                        analysisProgressLabel.setVisible(false);
                        analyzeBtn.setEnabled(true);
                        Notification.show(
                                ex.getMessage() != null ? ex.getMessage() : ex.getClass().getSimpleName(),
                                5000, Notification.Position.MIDDLE);
                    });
                }
            });
        });

        HorizontalLayout options = new HorizontalLayout(skipBlank, useAi, analyzeBtn);
        options.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        options.getStyle().set("flex-wrap", "wrap");

        VerticalLayout layout = new VerticalLayout(upload, options);
        layout.setPadding(false);
        layout.setSpacing(true);
        return layout;
    }

    private VerticalLayout buildBatchTab() {
        FileBuffer frontBuffer = new FileBuffer();
        Upload frontUpload = new Upload(frontBuffer);
        frontUpload.setAcceptedFileTypes(".pdf");
        frontUpload.setMaxFiles(1);
        frontUpload.setDropLabel(new Span(getTranslation("exams.bulk.front-pdf")));

        FileBuffer backBuffer = new FileBuffer();
        Upload backUpload = new Upload(backBuffer);
        backUpload.setAcceptedFileTypes(".pdf");
        backUpload.setMaxFiles(1);
        backUpload.setDropLabel(new Span(getTranslation("exams.bulk.back-pdf")));

        HorizontalLayout uploads = new HorizontalLayout(frontUpload, backUpload);
        uploads.setWidthFull();
        uploads.expand(frontUpload, backUpload);

        Checkbox reverseBack = new Checkbox(getTranslation("exams.bulk.option.reverse-back"), true);
        Checkbox skipBlank = new Checkbox(getTranslation("exams.bulk.option.skip-blank"), true);
        Checkbox useAi = new Checkbox(getTranslation("exams.bulk.option.ai-split"), true);

        Button analyzeBtn = new Button(getTranslation("exams.bulk.button.merge-analyze"), VaadinIcon.MAGIC.create());
        analyzeBtn.addThemeVariants(ButtonVariant.LUMO_PRIMARY);
        analyzeBtn.addClickListener(e -> {
            File frontFile = frontBuffer.getFileData() != null ? frontBuffer.getFileData().getFile() : null;
            if (frontFile == null || !frontFile.exists() || frontFile.length() == 0) {
                Notification.show(getTranslation("exams.bulk.error.no-front-pdf"), 3000, Notification.Position.MIDDLE);
                return;
            }
            try {
                File backFile = backBuffer.getFileData() != null ? backBuffer.getFileData().getFile() : null;
                Path backPath = (backFile != null && backFile.exists() && backFile.length() > 0)
                        ? backFile.toPath()
                        : null;
                PreparationResult res = bulkImportService.prepareFromBatchTempPdf(
                        assignmentId, frontFile.toPath(), backPath,
                        reverseBack.getValue(), skipBlank.getValue(), useAi.getValue());
                applyPreparationResult(res);
            } catch (Throwable ex) {
                Notification.show(
                        ex.getMessage() != null ? ex.getMessage() : ex.getClass().getSimpleName(),
                        5000, Notification.Position.MIDDLE);
            }
        });

        HorizontalLayout options = new HorizontalLayout(reverseBack, skipBlank, useAi, analyzeBtn);
        options.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        options.getStyle().set("flex-wrap", "wrap");

        VerticalLayout layout = new VerticalLayout(uploads, options);
        layout.setPadding(false);
        layout.setSpacing(true);
        return layout;
    }

    private void renderLiveProgress(AnalysisProgress progress) {
        analysisProgressBar.setIndeterminate(false);
        analysisProgressBar.setMax(progress.totalSteps());
        analysisProgressBar.setValue(Math.min(progress.currentStep(), progress.totalSteps()));
        String phaseText = "AI".equals(progress.phase())
                ? getTranslation("exams.bulk.progress.ai", progress.currentStep(), progress.totalSteps(), progress.currentLabel())
                : getTranslation("exams.bulk.progress.rendering", progress.currentStep(), progress.totalSteps(), progress.currentLabel());
        analysisProgressLabel.setText(phaseText);

        mappingList.removeAll();
        for (FileProgressItem item : progress.items()) {
            HorizontalLayout row = new HorizontalLayout();
            row.setWidthFull();
            row.setDefaultVerticalComponentAlignment(Alignment.CENTER);
            row.addClassNames(LumoUtility.Padding.XSMALL, LumoUtility.Border.ALL,
                    LumoUtility.BorderColor.CONTRAST_10, LumoUtility.BorderRadius.SMALL);

            Span name = new Span(item.label());
            name.addClassNames(LumoUtility.FontSize.SMALL, LumoUtility.FontWeight.MEDIUM);

            Span pages = new Span(item.pageCount() > 0
                    ? getTranslation("exams.bulk.pages-count", item.pageCount())
                    : "");
            pages.addClassNames(LumoUtility.FontSize.XSMALL, LumoUtility.TextColor.SECONDARY);

            Span badge = new Span(formatStatusBadgeText(item));
            badge.getElement().getThemeList().add("badge pill " + statusBadgeTheme(item.status()));

            row.add(name, pages, badge);
            row.expand(name);
            mappingList.add(row);
        }
    }

    private String formatStatusBadgeText(FileProgressItem item) {
        return switch (item.status()) {
            case "RENDERING" -> getTranslation("exams.bulk.status.rendering");
            case "RENDERED" -> getTranslation("exams.bulk.status.rendered");
            case "AI_ANALYZING" -> getTranslation("exams.bulk.status.ai-analyzing");
            case "DONE" -> item.detail() != null && !item.detail().isBlank()
                    ? getTranslation("exams.bulk.status.done-name", item.detail())
                    : getTranslation("exams.bulk.status.done");
            case "WARNING" -> getTranslation("exams.bulk.status.warning");
            default -> getTranslation("exams.bulk.status.pending");
        };
    }

    private String statusBadgeTheme(String status) {
        return switch (status) {
            case "RENDERING", "AI_ANALYZING" -> "primary";
            case "DONE" -> "success";
            case "WARNING" -> "error";
            default -> "contrast";
        };
    }

    private void applyPreparationResult(PreparationResult result) {
        cleanupTempFiles();
        this.currentResult = result;
        this.candidates = new ArrayList<>(result.candidates());
        summaryBanner.setText(getTranslation("exams.bulk.summary",
                candidates.size(), result.blankPagesSkipped(), unassignedStudents.size()));
        summaryBanner.setVisible(true);
        if (result.warningMessage() != null && !result.warningMessage().isBlank()) {
            Notification.show(
                    getTranslation("exams.bulk.ai-fallback-warning", result.warningMessage()),
                    6000, Notification.Position.MIDDLE);
        }
        refreshMappingList();
    }

    private void refreshMappingList() {
        mappingList.removeAll();
        Set<UUID> selectedElsewhere = collectSelectedStudentIds();

        for (int i = 0; i < candidates.size(); i++) {
            final int idx = i;
            ExamCandidate candidate = candidates.get(i);

            HorizontalLayout card = new HorizontalLayout();
            card.setWidthFull();
            card.setDefaultVerticalComponentAlignment(Alignment.CENTER);
            card.addClassNames(LumoUtility.Padding.SMALL, LumoUtility.Border.ALL,
                    LumoUtility.BorderColor.CONTRAST_10, LumoUtility.BorderRadius.MEDIUM);

            Image thumb = createPreviewImage(candidate.getPageFiles().get(0), candidate.getSuggestedRedaction(),
                    candidate.isApplyRedaction(), "96px", "130px");
            thumb.getStyle().set("cursor", "pointer").set("object-fit", "contain")
                    .set("border", "1px solid var(--lumo-contrast-20pct)");
            thumb.addClickListener(e -> openPreviewModal(candidate));

            Span sourceSpan = new Span(candidate.getSourceLabel() + " · "
                    + getTranslation("exams.bulk.pages-count", candidate.getPageCount()));
            sourceSpan.addClassNames(LumoUtility.FontWeight.SEMIBOLD, LumoUtility.FontSize.SMALL);

            String detected = candidate.getDetectedStudentName().isBlank()
                    ? getTranslation("exams.bulk.no-name-detected")
                    : getTranslation("exams.bulk.detected-name", candidate.getDetectedStudentName());
            Span detectedSpan = new Span(detected);
            detectedSpan.addClassNames(LumoUtility.FontSize.XSMALL, LumoUtility.TextColor.SECONDARY);

            VerticalLayout infoCol = new VerticalLayout(sourceSpan, detectedSpan);
            infoCol.setPadding(false);
            infoCol.setSpacing(false);
            infoCol.setWidth("260px");

            ComboBox<Student> studentSelect = new ComboBox<>(getTranslation("exams.bulk.select-student"));
            studentSelect.setWidth("260px");
            studentSelect.setClearButtonVisible(true);
            studentSelect.setItemLabelGenerator(this::formatStudentLabel);
            List<Student> available = filterAvailableStudents(candidate.getAssignedStudentId(), selectedElsewhere);
            studentSelect.setItems(available);
            if (candidate.getAssignedStudentId() != null) {
                available.stream()
                        .filter(s -> s.getId().equals(candidate.getAssignedStudentId()))
                        .findFirst()
                        .ifPresent(studentSelect::setValue);
            }
            studentSelect.addValueChangeListener(ev -> {
                if (!ev.isFromClient()) {
                    return;
                }
                candidate.setAssignedStudentId(ev.getValue() != null ? ev.getValue().getId() : null);
                refreshMappingList();
            });

            TextField newStudentField = new TextField(getTranslation("exams.bulk.new-student"));
            newStudentField.setWidth("190px");
            newStudentField.setPlaceholder(getTranslation("exams.bulk.new-student.placeholder"));
            if (candidate.getCreateNewStudentName() != null) {
                newStudentField.setValue(candidate.getCreateNewStudentName());
            } else if (candidate.getAssignedStudentId() == null && !candidate.getDetectedStudentName().isBlank()) {
                newStudentField.setPlaceholder(candidate.getDetectedStudentName());
            }
            newStudentField.setEnabled(candidate.getAssignedStudentId() == null);
            newStudentField.addValueChangeListener(ev -> {
                candidate.setCreateNewStudentName(ev.getValue());
                updateCommitButton();
            });

            Checkbox redactCheck = new Checkbox(getTranslation("exams.bulk.apply-redaction"),
                    candidate.isApplyRedaction());
            redactCheck.setEnabled(candidate.getSuggestedRedaction() != null);
            redactCheck.addValueChangeListener(ev -> {
                candidate.setApplyRedaction(ev.getValue());
                refreshMappingList();
            });

            Button previewBtn = new Button(VaadinIcon.SEARCH_PLUS.create(), e -> openPreviewModal(candidate));
            previewBtn.addThemeVariants(ButtonVariant.LUMO_TERTIARY_INLINE);
            previewBtn.setTooltipText(getTranslation("exams.bulk.preview"));

            HorizontalLayout rowControls = new HorizontalLayout(studentSelect, newStudentField, redactCheck, previewBtn);
            rowControls.setDefaultVerticalComponentAlignment(Alignment.END);
            rowControls.getStyle().set("flex-wrap", "wrap");

            if (idx > 0) {
                Button mergePrevBtn = new Button(VaadinIcon.COMPRESS_SQUARE.create(), e -> {
                    candidates.get(idx - 1).getPageFiles().addAll(candidate.getPageFiles());
                    candidates.remove(idx);
                    refreshMappingList();
                });
                mergePrevBtn.addThemeVariants(ButtonVariant.LUMO_TERTIARY_INLINE);
                mergePrevBtn.setTooltipText(getTranslation("exams.bulk.merge-previous"));
                rowControls.add(mergePrevBtn);
            }

            card.add(thumb, infoCol, rowControls);
            card.expand(rowControls);
            mappingList.add(card);
        }
        updateCommitButton();
    }

    private Set<UUID> collectSelectedStudentIds() {
        Set<UUID> selected = new HashSet<>();
        for (ExamCandidate c : candidates) {
            if (c.getAssignedStudentId() != null) {
                selected.add(c.getAssignedStudentId());
            }
        }
        return selected;
    }

    private List<Student> filterAvailableStudents(UUID currentId, Set<UUID> selectedElsewhere) {
        List<Student> available = new ArrayList<>();
        for (Student s : unassignedStudents) {
            if (s.getId().equals(currentId) || !selectedElsewhere.contains(s.getId())) {
                available.add(s);
            }
        }
        return available;
    }

    private String formatStudentLabel(Student s) {
        if (s.getDisplayAlias() != null && !s.getDisplayAlias().isBlank()) {
            return s.getDisplayAlias() + " (" + s.getExternalId() + ")";
        }
        return s.getExternalId();
    }

    private void updateCommitButton() {
        long ready = candidates.stream()
                .filter(c -> c.getAssignedStudentId() != null
                        || (c.getCreateNewStudentName() != null && !c.getCreateNewStudentName().isBlank()))
                .count();
        commitButton.setText(getTranslation("exams.bulk.button.commit", ready));
        commitButton.setEnabled(ready > 0);
    }

    private void commitImport() {
        try {
            int imported = bulkImportService.commitImport(assignmentId, candidates);
            close();
            if (onImportedCallback != null) {
                onImportedCallback.run();
            }
            Notification.show(getTranslation("exams.bulk.imported", imported), 3500, Notification.Position.MIDDLE);
        } catch (Throwable ex) {
            Notification.show(
                    ex.getMessage() != null ? ex.getMessage() : ex.getClass().getSimpleName(),
                    5000, Notification.Position.MIDDLE);
        }
    }

    private void openPreviewModal(ExamCandidate candidate) {
        Dialog preview = new Dialog();
        preview.setHeaderTitle(candidate.getSourceLabel());
        preview.setWidth("820px");
        preview.setMaxWidth("94vw");
        preview.setHeight("88vh");

        VerticalLayout pagesLayout = new VerticalLayout();
        pagesLayout.setWidthFull();
        pagesLayout.setPadding(false);
        pagesLayout.setSpacing(true);

        List<Path> pages = candidate.getPageFiles();
        for (int i = 0; i < pages.size(); i++) {
            Span label = new Span(getTranslation("exams.bulk.page-number", i + 1, pages.size()));
            label.addClassNames(LumoUtility.FontSize.SMALL, LumoUtility.TextColor.SECONDARY);
            RedactionBox box = (i == 0) ? candidate.getSuggestedRedaction() : null;
            boolean showBox = (i == 0) && candidate.isApplyRedaction();
            Image img = createPreviewImage(pages.get(i), box, showBox, "100%", "auto");
            img.getStyle().set("border", "1px solid var(--lumo-contrast-20pct)");
            pagesLayout.add(label, img);
        }

        Div scroll = new Div(pagesLayout);
        scroll.setSizeFull();
        scroll.getStyle().set("overflow-y", "auto");
        preview.add(scroll);

        Button closeBtn = new Button(getTranslation("admin.button.close"), e -> preview.close());
        preview.getFooter().add(closeBtn);
        preview.open();
    }

    private Image createPreviewImage(
            Path pageFile,
            RedactionBox overlay,
            boolean drawOverlay,
            String width,
            String height) {
        DownloadHandler handler = DownloadHandler.fromInputStream(event -> {
            byte[] data = loadPreviewBytes(pageFile, overlay, drawOverlay);
            return new DownloadResponse(
                    new ByteArrayInputStream(data),
                    "preview-" + UUID.randomUUID() + ".png",
                    "image/png",
                    data.length);
        });
        Image image = new Image(handler, "Scan preview");
        image.setWidth(width);
        image.setHeight(height);
        return image;
    }

    private byte[] loadPreviewBytes(Path pageFile, RedactionBox box, boolean drawOverlay) {
        try {
            byte[] raw = java.nio.file.Files.readAllBytes(pageFile);
            if (!drawOverlay || box == null) {
                return raw;
            }
            BufferedImage source = ImageIO.read(new ByteArrayInputStream(raw));
            if (source == null) {
                return raw;
            }
            BufferedImage copy = new BufferedImage(source.getWidth(), source.getHeight(), BufferedImage.TYPE_INT_RGB);
            Graphics2D g = copy.createGraphics();
            g.drawImage(source, 0, 0, null);
            int rx = (int) Math.round(box.x() * source.getWidth());
            int ry = (int) Math.round(box.y() * source.getHeight());
            int rw = Math.max(4, (int) Math.round(box.width() * source.getWidth()));
            int rh = Math.max(4, (int) Math.round(box.height() * source.getHeight()));
            g.setColor(new Color(220, 38, 38, 120));
            g.fillRect(rx, ry, rw, rh);
            g.setColor(Color.RED);
            g.drawRect(rx, ry, rw, rh);
            g.dispose();
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            ImageIO.write(copy, "png", out);
            return out.toByteArray();
        } catch (IOException ex) {
            return new byte[0];
        }
    }

    private void cleanupTempFiles() {
        if (currentResult != null) {
            currentResult.cleanup();
            currentResult = null;
        }
    }
}
