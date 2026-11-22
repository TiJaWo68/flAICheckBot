package de.in.fcb.ui.dashboard;

import java.util.Comparator;
import java.util.List;
import java.util.Locale;

import org.springframework.beans.factory.annotation.Autowired;

import com.vaadin.flow.component.button.Button;
import com.vaadin.flow.component.button.ButtonVariant;
import com.vaadin.flow.component.grid.Grid;
import com.vaadin.flow.component.grid.GridSortOrder;
import com.vaadin.flow.component.grid.GridVariant;
import com.vaadin.flow.component.html.H2;
import com.vaadin.flow.component.html.H3;
import com.vaadin.flow.component.html.Span;
import com.vaadin.flow.component.icon.VaadinIcon;
import com.vaadin.flow.component.orderedlayout.HorizontalLayout;
import com.vaadin.flow.component.orderedlayout.VerticalLayout;
import com.vaadin.flow.data.provider.SortDirection;
import com.vaadin.flow.data.renderer.ComponentRenderer;
import com.vaadin.flow.router.HasDynamicTitle;
import com.vaadin.flow.router.Route;
import com.vaadin.flow.theme.lumo.LumoUtility;

import de.in.fcb.admin.AppSettingService;
import de.in.fcb.ai.AiConfig;
import de.in.fcb.exams.AssignmentRepository;
import de.in.fcb.exams.DashboardService;
import de.in.fcb.exams.DashboardService.DashboardOverview;
import de.in.fcb.exams.DashboardService.HistoryItem;
import de.in.fcb.exams.DashboardService.OpenTaskItem;
import de.in.fcb.exams.SchoolClassRepository;
import de.in.fcb.exams.StudentWorkRepository;
import de.in.fcb.exams.StudentWorkStatus;
import de.in.fcb.exams.TestDefinitionRepository;
import de.in.fcb.i18n.DateFormatter;
import de.in.fcb.ui.ResponsiveStyles;
import de.in.fcb.ui.layout.MainLayout;
import jakarta.annotation.security.PermitAll;

/**
 * Landing dashboard displaying open teacher work items (OP-Liste) with direct
 * resume links and a sortable chronological activity history across classes,
 * tests, and exam assignments.
 */
@Route(value = "", layout = MainLayout.class)
@PermitAll
public class DashboardView extends VerticalLayout implements HasDynamicTitle {

    public DashboardView() {
        this(null, null, null, null, null, null);
    }

    @Autowired
    public DashboardView(
            @Autowired(required = false) AppSettingService appSettingService,
            @Autowired(required = false) SchoolClassRepository classRepository,
            @Autowired(required = false) TestDefinitionRepository testRepository,
            @Autowired(required = false) AssignmentRepository assignmentRepository,
            @Autowired(required = false) StudentWorkRepository studentWorkRepository,
            @Autowired(required = false) DashboardService dashboardService) {
        addClassName(ResponsiveStyles.DASHBOARD_VIEW);
        setSizeFull();
        setPadding(true);
        setSpacing(true);
        getStyle().set("overflow-y", "auto");

        VerticalLayout headerCard = new VerticalLayout();
        headerCard.setWidthFull();
        headerCard.setPadding(true);
        headerCard.setSpacing(false);
        headerCard.addClassNames(
                LumoUtility.Background.CONTRAST_5,
                LumoUtility.BorderRadius.LARGE,
                LumoUtility.Padding.MEDIUM);

        H2 heading = new H2(getTranslation("ui.dashboard.title"));
        heading.addClassNames(LumoUtility.Margin.NONE);

        HorizontalLayout topRow = new HorizontalLayout(heading);
        topRow.setWidthFull();
        topRow.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        topRow.expand(heading);

        if (appSettingService != null) {
            AiConfig aiConfig = appSettingService.getAiConfig();
            Span aiBadge = new Span(aiConfig.isConfigured()
                    ? getTranslation("ui.dashboard.ai-status.configured",
                            getTranslation("admin.settings.ai.preset." + aiConfig.preset().name()),
                            aiConfig.normalizedModel())
                    : getTranslation("ui.dashboard.ai-status.unconfigured"));
            aiBadge.getElement().getThemeList().add("badge");
            aiBadge.getElement().getThemeList().add(aiConfig.isConfigured() ? "success" : "contrast");
            topRow.add(aiBadge);
        }

        headerCard.add(topRow);

        if (classRepository != null && testRepository != null
                && assignmentRepository != null && studentWorkRepository != null) {
            HorizontalLayout kpiRow = new HorizontalLayout(
                    createKpiCard(getTranslation("ui.dashboard.kpi.classes"), classRepository.count()),
                    createKpiCard(getTranslation("ui.dashboard.kpi.tests"), testRepository.count()),
                    createKpiCard(getTranslation("ui.dashboard.kpi.assignments"), assignmentRepository.count()),
                    createKpiCard(getTranslation("ui.dashboard.kpi.graded"),
                            studentWorkRepository.countByStatusIn(
                                    List.of(StudentWorkStatus.AI_GRADED, StudentWorkStatus.REVIEWED))));
            kpiRow.setWidthFull();
            kpiRow.getStyle().set("flex-wrap", "wrap");
            headerCard.add(kpiRow);
        }

        add(headerCard);

        if (dashboardService != null) {
            DashboardOverview overview = dashboardService.loadOverview();
            add(createOpenTasksSection(overview.openTasks()));
            add(createHistorySection(overview.history()));
        }
    }

    private VerticalLayout createOpenTasksSection(List<OpenTaskItem> openTasks) {
        VerticalLayout section = new VerticalLayout();
        section.setWidthFull();
        section.setPadding(true);
        section.setSpacing(true);
        section.addClassNames(
                LumoUtility.Background.CONTRAST_5,
                LumoUtility.BorderRadius.LARGE,
                LumoUtility.Padding.MEDIUM);

        H3 title = new H3(getTranslation("ui.dashboard.open-tasks.title"));
        title.addClassNames(LumoUtility.Margin.NONE, LumoUtility.FontSize.LARGE);
        section.add(title);

        if (openTasks.isEmpty()) {
            Span empty = new Span(getTranslation("ui.dashboard.open-tasks.empty"));
            empty.addClassNames(LumoUtility.TextColor.SECONDARY);
            section.add(empty);
            return section;
        }

        Grid<OpenTaskItem> grid = new Grid<>(OpenTaskItem.class, false);
        grid.setWidthFull();
        grid.setAllRowsVisible(true);
        grid.addThemeVariants(GridVariant.LUMO_ROW_STRIPES, GridVariant.LUMO_COMPACT);

        grid.addColumn(new ComponentRenderer<>(this::renderOpenTaskLink))
                .setHeader(getTranslation("ui.dashboard.open-tasks.col.task"))
                .setFlexGrow(2);
        grid.addColumn(OpenTaskItem::className)
                .setHeader(getTranslation("exams.assignments.col.class"))
                .setSortable(true)
                .setAutoWidth(true);
        grid.addColumn(OpenTaskItem::testTitle)
                .setHeader(getTranslation("exams.assignments.col.test"))
                .setSortable(true)
                .setAutoWidth(true);
        grid.addColumn(item -> DateFormatter.formatDateTime(item.startedAt(), getLocale()))
                .setHeader(getTranslation("ui.dashboard.col.started"))
                .setComparator(Comparator.comparing(OpenTaskItem::startedAt,
                        Comparator.nullsLast(Comparator.naturalOrder())))
                .setSortable(true)
                .setAutoWidth(true);
        grid.addColumn(item -> DateFormatter.formatDateTime(item.lastModifiedAt(), getLocale()))
                .setHeader(getTranslation("ui.dashboard.col.updated"))
                .setComparator(Comparator.comparing(OpenTaskItem::lastModifiedAt,
                        Comparator.nullsLast(Comparator.naturalOrder())))
                .setSortable(true)
                .setAutoWidth(true);

        grid.setItems(openTasks);
        section.add(grid);
        return section;
    }

    private VerticalLayout createHistorySection(List<HistoryItem> history) {
        VerticalLayout section = new VerticalLayout();
        section.setWidthFull();
        section.setPadding(true);
        section.setSpacing(true);
        section.addClassNames(
                LumoUtility.Background.CONTRAST_5,
                LumoUtility.BorderRadius.LARGE,
                LumoUtility.Padding.MEDIUM);

        H3 title = new H3(getTranslation("ui.dashboard.history.title"));
        title.addClassNames(LumoUtility.Margin.NONE, LumoUtility.FontSize.LARGE);
        section.add(title);

        Grid<HistoryItem> grid = new Grid<>(HistoryItem.class, false);
        grid.setWidthFull();
        grid.setMinHeight("260px");
        grid.addThemeVariants(GridVariant.LUMO_ROW_STRIPES, GridVariant.LUMO_COLUMN_BORDERS);

        grid.addColumn(item -> formatHistoryType(item.type()))
                .setHeader(getTranslation("ui.dashboard.history.col.type"))
                .setSortable(true)
                .setAutoWidth(true);
        grid.addColumn(new ComponentRenderer<>(item -> createNavigateButton(item.title(), item.targetRoute())))
                .setHeader(getTranslation("ui.dashboard.history.col.name"))
                .setComparator(Comparator.comparing(HistoryItem::title, String.CASE_INSENSITIVE_ORDER))
                .setSortable(true)
                .setFlexGrow(1);
        grid.addColumn(HistoryItem::className)
                .setHeader(getTranslation("exams.assignments.col.class"))
                .setSortable(true)
                .setAutoWidth(true);
        grid.addColumn(HistoryItem::testTitle)
                .setHeader(getTranslation("exams.assignments.col.test"))
                .setSortable(true)
                .setAutoWidth(true);
        grid.addColumn(HistoryItem::statusSummary)
                .setHeader(getTranslation("admin.grid.column.status"))
                .setSortable(true)
                .setAutoWidth(true);
        grid.addColumn(item -> DateFormatter.formatDateTime(item.startedAt(), getLocale()))
                .setHeader(getTranslation("ui.dashboard.col.started"))
                .setComparator(Comparator.comparing(HistoryItem::startedAt,
                        Comparator.nullsLast(Comparator.naturalOrder())))
                .setSortable(true)
                .setAutoWidth(true);
        Grid.Column<HistoryItem> updatedCol = grid
                .addColumn(item -> DateFormatter.formatDateTime(item.lastModifiedAt(), getLocale()))
                .setHeader(getTranslation("ui.dashboard.col.updated"))
                .setComparator(Comparator.comparing(HistoryItem::lastModifiedAt,
                        Comparator.nullsLast(Comparator.naturalOrder())))
                .setSortable(true)
                .setAutoWidth(true);

        grid.setItems(history);
        grid.sort(List.of(new GridSortOrder<>(updatedCol, SortDirection.DESCENDING)));
        section.add(grid);
        return section;
    }

    private Button renderOpenTaskLink(OpenTaskItem item) {
        String label = formatOpenTaskText(item);
        return createNavigateButton(label, item.targetRoute());
    }

    private Button createNavigateButton(String label, String route) {
        Button link = new Button(label, VaadinIcon.ARROW_RIGHT.create(),
                e -> getUI().ifPresent(ui -> ui.navigate(route)));
        link.addThemeVariants(ButtonVariant.LUMO_TERTIARY_INLINE);
        return link;
    }

    private String formatOpenTaskText(OpenTaskItem item) {
        return switch (item.type()) {
            case IMPORT_SUBMISSIONS -> getTranslation("ui.dashboard.task.import-submissions",
                    item.count(), item.title(), item.className());
            case GRADE_UPLOADED -> getTranslation("ui.dashboard.task.grade-uploaded",
                    item.count(), item.title(), item.className());
            case REVIEW_MISSING -> getTranslation("ui.dashboard.task.review-missing",
                    item.count(), item.title(), item.className());
            case FIX_ERROR -> getTranslation("ui.dashboard.task.fix-error",
                    item.count(), item.title(), item.className());
            case ADD_TEST_TASKS -> getTranslation("ui.dashboard.task.add-test-tasks", item.title());
            case ADD_STUDENTS -> getTranslation("ui.dashboard.task.add-students", item.className());
        };
    }

    private String formatHistoryType(DashboardService.HistoryType type) {
        return getTranslation("ui.dashboard.history.type." + type.name());
    }

    private VerticalLayout createKpiCard(String label, long value) {
        VerticalLayout kpi = new VerticalLayout();
        kpi.setPadding(true);
        kpi.setSpacing(false);
        kpi.getStyle().set("min-width", "150px");
        kpi.getStyle().set("flex", "1 1 150px");
        kpi.addClassNames(LumoUtility.Background.CONTRAST_10, LumoUtility.BorderRadius.MEDIUM);

        Span lbl = new Span(label);
        lbl.addClassNames(LumoUtility.FontSize.SMALL, LumoUtility.TextColor.SECONDARY);

        Span val = new Span(String.valueOf(value));
        val.addClassNames(LumoUtility.FontSize.XXLARGE, LumoUtility.FontWeight.BOLD);

        kpi.add(lbl, val);
        return kpi;
    }

    @Override
    public String getPageTitle() {
        return getTranslation("ui.dashboard.page-title");
    }

    @Override
    public Locale getLocale() {
        return super.getLocale();
    }
}
