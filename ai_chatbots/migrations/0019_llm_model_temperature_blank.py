from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("ai_chatbots", "0018_azure_model_names"),
    ]

    operations = [
        migrations.AlterField(
            model_name="llmmodel",
            name="temperature",
            field=models.FloatField(blank=True, default=None, null=True),
        ),
    ]
