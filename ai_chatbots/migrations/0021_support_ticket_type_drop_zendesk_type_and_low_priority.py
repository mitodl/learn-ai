from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("ai_chatbots", "0020_support_ticket_routing"),
    ]

    operations = [
        migrations.RemoveField(
            model_name="supporttickettype",
            name="zendesk_type",
        ),
        migrations.RemoveField(
            model_name="supporttickettype",
            name="low_priority",
        ),
    ]
