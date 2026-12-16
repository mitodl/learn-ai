"""Make User.global_id unique, with NULL for users that have no Keycloak sub."""

from django.db import migrations, models


def blank_global_id_to_null(apps, schema_editor):
    """Move "" to NULL so local users don't collide on the unique constraint."""
    User = apps.get_model("users", "User")
    User.objects.filter(global_id="").update(global_id=None)


class Migration(migrations.Migration):
    dependencies = [
        ("users", "0002_userprofile"),
    ]

    operations = [
        migrations.AlterField(
            model_name="user",
            name="global_id",
            field=models.CharField(blank=True, default=None, max_length=128, null=True),
        ),
        migrations.RunPython(blank_global_id_to_null, migrations.RunPython.noop),
        migrations.AlterField(
            model_name="user",
            name="global_id",
            field=models.CharField(
                blank=True, default=None, max_length=128, null=True, unique=True
            ),
        ),
    ]
