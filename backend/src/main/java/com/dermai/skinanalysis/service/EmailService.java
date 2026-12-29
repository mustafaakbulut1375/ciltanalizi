package com.dermai.skinanalysis.service;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.mail.SimpleMailMessage;
import org.springframework.mail.javamail.JavaMailSender;
import org.springframework.stereotype.Service;

@Service
@RequiredArgsConstructor
@Slf4j
public class EmailService {

    private final ObjectProvider<JavaMailSender> mailSenderProvider;

    @Value("${spring.mail.username:}")
    private String mailUsername;

    @Value("${spring.mail.password:}")
    private String mailPassword;

    @Value("${app.mail.from:noreply@dermai.local}")
    private String fromAddress;

    @Value("${app.mail.dev-fallback:true}")
    private boolean devFallback;

    public record SendResult(boolean sentViaSmtp, String devCode) {}

    public SendResult sendVerificationCode(String toEmail, String code) {
        JavaMailSender mailSender = mailSenderProvider.getIfAvailable();
        boolean smtpConfigured = mailSender != null
                && mailUsername != null && !mailUsername.isBlank()
                && mailPassword != null && !mailPassword.isBlank();

        if (smtpConfigured) {
            SimpleMailMessage message = new SimpleMailMessage();
            message.setFrom(fromAddress != null && !fromAddress.isBlank() ? fromAddress : mailUsername);
            message.setTo(toEmail);
            message.setSubject("DermAI - E-posta Doğrulama Kodunuz");
            message.setText(
                    "Merhaba,\n\n" +
                    "DermAI kayıt işleminizi tamamlamak için 6 haneli doğrulama kodunuz:\n\n" +
                    "    " + code + "\n\n" +
                    "Bu kod 10 dakika boyunca geçerlidir.\n" +
                    "Bu işlemi siz başlatmadıysanız bu e-postayı dikkate almayınız.\n\n" +
                    "DermAI Cilt Analizi Sistemi"
            );
            mailSender.send(message);
            log.info("Doğrulama kodu SMTP üzerinden gönderildi: {}", toEmail);
            return new SendResult(true, null);
        }

        if (!devFallback) {
            throw new IllegalStateException("E-posta sunucusu (SMTP) yapılandırılmamış.");
        }

        log.warn("==========================================================");
        log.warn("SMTP yapılandırılmadığı için geliştirici modunda kod üretildi!");
        log.warn("Alıcı E-posta : {}", toEmail);
        log.warn("Doğrulama Kodu: {}", code);
        log.warn("==========================================================");
        return new SendResult(false, code);
    }
}
