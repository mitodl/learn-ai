from django.db import migrations


def name_azure_models_by_litellm_id(apps, schema_editor):
    """
    Name each azure/ model after its litellm_id.

    0013 and 0017 gave the azure/ rows the same name as the openai/ rows, and
    the model dropdowns show the name, so the two could not be told apart.
    Rows already renamed by hand are left as they are.
    """
    LLMModel = apps.get_model("ai_chatbots", "LLMModel")
    for model in LLMModel.objects.filter(litellm_id__startswith="azure/"):
        if model.name == model.litellm_id.removeprefix("azure/"):
            model.name = model.litellm_id
            model.save(update_fields=["name"])


class Migration(migrations.Migration):
    dependencies = [
        ("ai_chatbots", "0017_gpt_6_models"),
    ]

    operations = [
        migrations.RunPython(
            name_azure_models_by_litellm_id, reverse_code=migrations.RunPython.noop
        ),
    ]
