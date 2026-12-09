import django.core.validators
import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("ai_chatbots", "0021_support_ticket_type_drop_zendesk_type_and_low_priority"),
    ]

    operations = [
        migrations.RenameModel(old_name="SupportTeam", new_name="SupportGroup"),
        migrations.RenameField(
            model_name="supporttickettype", old_name="team", new_name="group"
        ),
        migrations.AlterField(
            model_name="supportgroup",
            name="key",
            field=models.CharField(
                help_text=(
                    "Used in the ticket's tag, such as tim_group_mit_learn. Name it "
                    "after its Zendesk group."
                ),
                max_length=40,
                unique=True,
                validators=[
                    django.core.validators.RegexValidator(
                        "^[a-z0-9_]+\\Z",
                        (
                            "Lowercase letters, digits and underscores only: "
                            "the key becomes a Zendesk tag."
                        ),
                    )
                ],
            ),
        ),
        migrations.AlterField(
            model_name="supporttickettype",
            name="group",
            field=models.ForeignKey(
                blank=True,
                help_text=(
                    "The Zendesk group these tickets go to. Blank leaves it to Zendesk."
                ),
                null=True,
                on_delete=django.db.models.deletion.PROTECT,
                to="ai_chatbots.supportgroup",
            ),
        ),
    ]
