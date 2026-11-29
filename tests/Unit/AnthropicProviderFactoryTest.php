<?php

/*
 * This file is part of PapiAI,
 * A simple but powerful PHP library for building AI agents.
 *
 * (c) Marcello Duarte <marcello.duarte@gmail.com>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */

declare(strict_types=1);

use PapiAI\Anthropic\AnthropicProvider;
use PapiAI\Anthropic\AnthropicProviderFactory;
use PapiAI\Anthropic\Compaction;
use PapiAI\Anthropic\ThinkingReplay;
use PapiAI\Anthropic\ToolResultClearing;
use PapiAI\Core\Effort;
use PapiAI\Core\Exception\ConfigurationException;
use PapiAI\Core\Factory\ComposerDiscovery;
use PapiAI\Core\Http\Timeouts;

describe('AnthropicProviderFactory', function () {
    beforeEach(function () {
        $this->factory = new AnthropicProviderFactory();
        $this->property = fn (object $provider, string $name): mixed => (fn () => $this->{$name})->call($provider);
    });

    it('is named after its package', function () {
        expect($this->factory->name())->toBe('anthropic');
        expect($this->factory->package())->toBe('papi-ai/anthropic');
    });

    it('is declared in composer.json, where discovery looks for it', function () {
        $manifest = json_decode((string) file_get_contents(__DIR__ . '/../../composer.json'), true);

        expect($manifest['name'])->toBe($this->factory->package());
        expect($manifest['type'])->toBe(ComposerDiscovery::PACKAGE_TYPE);
        expect($manifest['extra']['papi']['factory'])->toBe(AnthropicProviderFactory::class);
    });

    it('takes what the constructor takes', function () {
        expect(array_map(fn ($setting) => $setting->name, $this->factory->settings()))
            ->toBe(['api_key', 'model', 'max_tokens', 'effort', 'replay_thinking', 'compact_at', 'clear_tool_results_at', 'connect_timeout', 'timeout', 'stream_idle_timeout']);
    });

    it('builds the provider from its settings', function () {
        $provider = $this->factory->create([
            'api_key' => 'k',
            'model' => 'custom-model',
            'max_tokens' => 1024,
            'effort' => 'high',
        ]);

        expect($provider)->toBeInstanceOf(AnthropicProvider::class);
        expect(($this->property)($provider, 'apiKey'))->toBe('k');
        expect(($this->property)($provider, 'defaultModel'))->toBe('custom-model');
        expect(($this->property)($provider, 'defaultMaxTokens'))->toBe(1024);
        expect(($this->property)($provider, 'defaultEffort'))->toBe(Effort::High);
    });

    it('leaves what it is not given to the provider\'s own defaults', function () {
        $provider = $this->factory->create(['api_key' => 'k']);

        expect(($this->property)($provider, 'defaultModel'))->toBe(AnthropicProvider::MODEL_CLAUDE_SONNET_5_5);
    });

    it('builds replay and server-side context management from their settings', function () {
        $provider = $this->factory->create([
            'api_key' => 'k',
            'replay_thinking' => 'drop_on_edit',
            'compact_at' => '80000',
            'clear_tool_results_at' => 40000,
        ]);

        expect(($this->property)($provider, 'thinkingReplay'))->toBe(ThinkingReplay::DropOnEdit);
        expect(($this->property)($provider, 'contextEdits'))->toEqual([new ToolResultClearing(40000), new Compaction(80000)]);
    });

    it('replays nothing and manages no context unless told to', function () {
        $provider = $this->factory->create(['api_key' => 'k']);

        expect(($this->property)($provider, 'thinkingReplay'))->toBe(ThinkingReplay::Off);
        expect(($this->property)($provider, 'contextEdits'))->toBe([]);
    });

    it('refuses a replay setting it does not know', function () {
        expect(fn () => $this->factory->create(['api_key' => 'k', 'replay_thinking' => 'yes']))->toThrow(
            ConfigurationException::class,
            'Setting "replay_thinking" of provider "anthropic" must be one of "off", "fail_on_edit", "drop_on_edit"; "yes" given.',
        );
    });

    it('refuses a compaction trigger the API would reject', function () {
        expect(fn () => $this->factory->create(['api_key' => 'k', 'compact_at' => 1000]))->toThrow(
            ConfigurationException::class,
            'Setting "compact_at" of provider "anthropic" is invalid: Compaction cannot trigger below 50000 input tokens; 1000 given.',
        );
    });

    it('takes its timeouts from the settings, in seconds', function () {
        $provider = $this->factory->create(['api_key' => 'k', 'connect_timeout' => 5, 'timeout' => 120, 'stream_idle_timeout' => 30]);

        expect(($this->property)($provider, 'timeouts'))->toEqual(new Timeouts(connect: 5, total: 120, idle: 30));
    });

    it('keeps the usual timeouts when none is set', function () {
        expect(($this->property)($this->factory->create(['api_key' => 'k']), 'timeouts'))->toEqual(new Timeouts());
    });

    it('refuses to build without its required settings', function () {
        expect(fn () => $this->factory->create([]))
            ->toThrow(ConfigurationException::class, 'Provider "anthropic" needs the "api_key" setting');
    });
});
