package de.in.fcb.i18n;

import java.time.LocalDate;
import java.time.OffsetDateTime;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.time.format.FormatStyle;
import java.util.Locale;

/**
 * Formats calendar dates and timestamps according to the session locale.
 */
public final class DateFormatter {

    private static final DateTimeFormatter DATE_TIME_DE = DateTimeFormatter.ofPattern("dd.MM.yyyy HH:mm");

    private DateFormatter() {
    }

    public static String format(LocalDate date, Locale locale) {
        if (date == null) {
            return "";
        }
        Locale effective = locale == null ? Locale.GERMANY : locale;
        return DateTimeFormatter.ofLocalizedDate(FormatStyle.MEDIUM).withLocale(effective).format(date);
    }

    public static String formatDateTime(OffsetDateTime dateTime, Locale locale) {
        if (dateTime == null) {
            return "-";
        }
        return DATE_TIME_DE.withLocale(locale != null ? locale : Locale.GERMANY)
                .format(dateTime.atZoneSameInstant(ZoneId.systemDefault()));
    }
}
