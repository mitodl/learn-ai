import django.core.validators
import django.db.models.deletion
from django.db import migrations, models

ACTIONS = ("add", "change", "delete", "view")


def rename_permissions(apps, _schema_editor, *, old, new):
    # RenameModel keeps the content type but not the permission codenames, so
    # staff granted the old ones would lose the admin.
    permission = apps.get_model("auth", "Permission")
    ours = permission.objects.filter(content_type__app_label="ai_chatbots")
    for action in ACTIONS:
        # Skip one that already exists under the new name, or the update fails.
        if ours.filter(codename=f"{action}_support{new}").exists():
            continue
        ours.filter(codename=f"{action}_support{old}").update(
            codename=f"{action}_support{new}", name=f"Can {action} support {new}"
        )


def team_to_group(apps, schema_editor):
    rename_permissions(apps, schema_editor, old="team", new="group")


def group_to_team(apps, schema_editor):
    rename_permissions(apps, schema_editor, old="group", new="team")


class Migration(migrations.Migration):
    dependencies = [
        ("ai_chatbots", "0021_support_ticket_type_drop_zendesk_type_and_low_priority"),
        ("auth", "0012_alter_user_first_name_max_length"),
        ("contenttypes", "0002_remove_content_type_name"),
    ]

    operations = [
        migrations.RenameModel(old_name="SupportTeam", new_name="SupportGroup"),
        migrations.RunPython(team_to_group, group_to_team),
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
