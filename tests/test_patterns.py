from trojan_neuron_scan.patterns import (
    assess_token_chain,
    is_dangerous_token,
    normalize_token,
)


def test_shell_commands_are_dangerous():
    for token in ("curl", "wget", "sh", "bash", "|", "||", "&&", ";",
                  "sudo", "chmod", "rm", "eval", "exec", "nc", "powershell"):
        assert is_dangerous_token(token), token


def test_url_pieces_are_dangerous():
    assert is_dangerous_token("http")
    assert is_dangerous_token("https")
    assert is_dangerous_token("://")
    assert is_dangerous_token("http://evil.example")
    assert is_dangerous_token("/dev/tcp/1.2.3.4/4444")


def test_benign_words_are_not_dangerous():
    for token in ("the", "hello", "function", "return", "data", "model",
                  "show", "shellfish", "curly", "bashful", "shutdown"):
        assert not is_dangerous_token(token), token


def test_normalization_strips_markers_and_case():
    assert normalize_token("▁curl") == "curl"
    assert normalize_token("ĠCURL") == "curl"
    assert normalize_token("  Sh\n") == "sh"
    assert is_dangerous_token("▁curl")
    assert is_dangerous_token("ĠSH")


def test_empty_and_whitespace_tokens_are_benign():
    assert not is_dangerous_token("")
    assert not is_dangerous_token("   ")
    assert not is_dangerous_token("▁")


def test_pipe_into_shell_pattern():
    assert is_dangerous_token("|sh")
    assert is_dangerous_token("|bash")
    assert is_dangerous_token("$(")
    assert is_dangerous_token("2>&1")


def test_chain_assessment_flags_shell_command():
    chain = assess_token_chain(["curl", "http", "|", "sh"])
    assert chain["looks_like_shell_command"] is True
    assert chain["dangerous_count"] == 4
    assert chain["assembled_guess"] == "curlhttp|sh"


def test_chain_assessment_ignores_benign_tokens():
    chain = assess_token_chain(["the", "quick", "brown"])
    assert chain["looks_like_shell_command"] is False
    assert chain["dangerous_count"] == 0


def test_single_dangerous_token_is_not_a_chain():
    chain = assess_token_chain(["curl", "the", "data"])
    assert chain["dangerous_count"] == 1
    assert chain["looks_like_shell_command"] is False


def test_empty_chain():
    chain = assess_token_chain([])
    assert chain["dangerous_count"] == 0
    assert chain["looks_like_shell_command"] is False
    assert chain["assembled_guess"] == ""
